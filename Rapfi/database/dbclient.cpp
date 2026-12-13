/*
 *  Rapfi, a Gomoku/Renju playing engine supporting piskvork protocol.
 *  Copyright (C) 2022  Rapfi developers
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "dbclient.h"

#include "../game/board.h"
#include "../game/scopedmove.h"
#include "dbconfig.h"
#include "dbsweep.h"

#include <algorithm>
#include <functional>
#include <map>
#include <stdexcept>

namespace {

using namespace Database;

/// Compare two label to see which one is more valuable
/// @return 1 if lhs label is more valuable, -1 if rhs label is more valuable.
inline int labelCompare(DBLabel lhs, DBLabel rhs)
{
    if (lhs != rhs) {
        if (isDeterminedLabel(lhs))
            return 1;
        if (isDeterminedLabel(rhs))
            return -1;
    }
    return 0;
}

/// Get the rank of the depth-bound of a record
inline int
depthBoundRank(const DBRecord &record, int overwriteExactBias, int overwriteDepthBoundBias)
{
    return record.depth()
           + (overwriteExactBias - std::min(overwriteDepthBoundBias, 0))
                 * (record.bound() == BOUND_EXACT);
};

/// Get the rank of a mate (determined) record
inline int mateRank(const DBRecord &record)
{
    return std::abs((int)record.value) * 2 + (record.bound() == BOUND_EXACT);
}

/// Check if a DBKey is symmetry under the given transform.
bool isDBKeySymmetry(const DBKey &key, TransformType transform)
{
    if (key.boardWidth != key.boardHeight && !isRectangleTransform(transform))
        return false;

    std::map<StonePos, Color> stones;
    for (auto s = key.blackStonesBegin(); s < key.blackStonesEnd(); s++)
        stones[*s] = BLACK;
    for (auto s = key.whiteStonesBegin(); s < key.whiteStonesEnd(); s++)
        stones[*s] = WHITE;

    for (const auto &[stone, color] : stones) {
        Pos      pos       = {stone.x, stone.y};
        Pos      tPos      = applyTransform(pos, key.boardWidth, key.boardHeight, transform);
        StonePos tStonePos = {tPos.x(), tPos.y()};

        auto it = stones.find(tStonePos);
        if (it == stones.end() || it->second != color)
            return false;
    }

    return true;
}

/// Maps board positions to the canonical position that serves as their board-text
/// slot in records of a key: apply the key's canonicalizing transform, then fold
/// with min over every transform the key is symmetric under (a symmetric key makes
/// several positions equivalent, and the smallest one is the storage slot).
/// Symmetry flags are precomputed at construction since isDBKeySymmetry is not
/// cheap and one mapper is typically applied to many positions.
class CanonicalPosMapper
{
public:
    CanonicalPosMapper(const DBKey &key, int boardSize, TransformType keyTransform)
        : boardSize(boardSize)
        , keyTransform(keyTransform)
    {
        for (int t = IDENTITY + 1; t < TRANS_NB; t++)
            isKeySymmetry[t] = isDBKeySymmetry(key, (TransformType)t);
    }

    Pos operator()(Pos pos) const
    {
        Pos canonicalPos = applyTransform(pos, boardSize, keyTransform);
        for (int t = IDENTITY + 1; t < TRANS_NB; t++) {
            if (isKeySymmetry[t]) {
                Pos transformedPos = applyTransform(canonicalPos, boardSize, (TransformType)t);
                canonicalPos       = std::min(canonicalPos, transformedPos);
            }
        }
        return canonicalPos;
    }

private:
    int           boardSize;
    TransformType keyTransform;
    bool          isKeySymmetry[TRANS_NB];
};

}  // namespace

namespace Database {

DBKey constructDBKey(const Board &board, Rule rule, TransformType *transType)
{
    // Build the identity-transform key from the board's move history, then
    // reduce it to the smallest key across all symmetries.
    DBKey    key;
    StonePos whiteStones[MAX_MOVES];
    key.rule           = rule;
    key.boardWidth     = board.size();
    key.boardHeight    = board.size();
    key.sideToMove     = board.sideToMove();
    key.numBlackStones = 0;
    key.numWhiteStones = 0;

    for (int ply = 0; ply < board.ply(); ply++) {
        Pos move = board.getHistoryMove(ply);
        if (move == Pos::PASS)
            continue;

        Color c = board.get(move);
        if (c == BLACK)
            key.stones[key.numBlackStones++] = {move.x(), move.y()};
        else if (c == WHITE)
            whiteStones[key.numWhiteStones++] = {move.x(), move.y()};
    }

    std::sort(key.stones, key.stones + key.numBlackStones, std::less<StonePos>());
    std::copy(whiteStones, whiteStones + key.numWhiteStones, key.stones + key.numBlackStones);
    std::sort(key.stones + key.numBlackStones,
              key.stones + key.numBlackStones + key.numWhiteStones,
              std::less<StonePos>());

    toSmallestDBKey(key, transType);
    return key;
}

void toSmallestDBKey(DBKey &key, TransformType *transType)
{
    DBKey  transformedKeys[TRANS_NB - 1];
    int    smallestIndex = 0;
    DBKey *smallestKey   = &key;

    // Construct 8 symmetry database keys, and find the smallest one
    for (int trans = IDENTITY + 1; trans < TRANS_NB; trans++) {
        DBKey &transKey         = transformedKeys[trans - 1];
        transKey.rule           = key.rule;
        transKey.boardWidth     = key.boardWidth;
        transKey.boardHeight    = key.boardHeight;
        transKey.sideToMove     = key.sideToMove;
        transKey.numBlackStones = key.numBlackStones;
        transKey.numWhiteStones = key.numWhiteStones;

        size_t numStones = 0;
        for (const StonePos *pos = key.blackStonesBegin(); pos < key.whiteStonesEnd(); pos++) {
            Pos originPos {pos->x, pos->y};
            Pos transformedPos = applyTransform(originPos, key.boardWidth, (TransformType)trans);
            transKey.stones[numStones++] = {transformedPos.x(), transformedPos.y()};
        }

        std::sort(transKey.stones,
                  transKey.stones + transKey.numBlackStones,
                  std::less<StonePos>());
        std::sort(transKey.stones + transKey.numBlackStones,
                  transKey.stones + transKey.numBlackStones + transKey.numWhiteStones,
                  std::less<StonePos>());

        if (transKey < *smallestKey)
            smallestIndex = trans, smallestKey = &transKey;
    }

    // Copy smallest index back to the key
    if (smallestIndex > 0)
        key = *smallestKey;

    if (transType)
        *transType = static_cast<TransformType>(smallestIndex);
}

Detail::ParentKeyGenerator::ParentKeyGenerator(const DBKey &key) : key(key)
{
    assert(key.boardWidth == key.boardHeight);
    // Sort each child symmetry once; removing one occurrence preserves its order.
    for (int trans = IDENTITY + 1; trans < TRANS_NB; trans++) {
        StonePos *stones   = transformedStones[trans - 1];
        size_t    numStones = 0;
        for (const StonePos *pos = key.blackStonesBegin(); pos < key.whiteStonesEnd(); pos++) {
            Pos transformedPos =
                applyTransform({pos->x, pos->y}, key.boardWidth, (TransformType)trans);
            stones[numStones++] = {transformedPos.x(), transformedPos.y()};
        }
        std::sort(stones, stones + key.numBlackStones, std::less<StonePos>());
        std::sort(stones + key.numBlackStones, stones + key.numStones(), std::less<StonePos>());
    }
}

TransformType Detail::ParentKeyGenerator::makeParent(const StonePos *excludePos,
                                                    DBKey          &parentKey) const
{
    auto it = std::copy(key.blackStonesBegin(), excludePos, parentKey.stones);
    std::copy(excludePos + 1, key.whiteStonesEnd(), it);
    TransformType smallestTransform = IDENTITY;

    for (int trans = IDENTITY + 1; trans < TRANS_NB; trans++) {
        const StonePos *stones = transformedStones[trans - 1];
        Pos transformedPos =
            applyTransform({excludePos->x, excludePos->y}, key.boardWidth, (TransformType)trans);
        StonePos excluded {transformedPos.x(), transformedPos.y()};
        const bool removeBlack = parentKey.sideToMove == BLACK;
        const StonePos *begin = stones + (removeBlack ? 0 : key.numBlackStones);
        const StonePos *end = stones + (removeBlack ? key.numBlackStones : key.numStones());
        const StonePos *excludedIt = std::lower_bound(begin, end, excluded);
        assert(excludedIt != end && *excludedIt == excluded);

        // Removing any one equal occurrence preserves repeated-coordinate keys.
        // Compare bytes, just as DBKey does, and retain the first transform on ties.
        size_t prefixBytes = (excludedIt - stones) * sizeof(StonePos);
        size_t suffixBytes = (stones + key.numStones() - excludedIt - 1) * sizeof(StonePos);
        int comparison = std::memcmp(stones, parentKey.stones, prefixBytes);
        if (comparison == 0)
            comparison = std::memcmp(excludedIt + 1,
                                     reinterpret_cast<const char *>(parentKey.stones)
                                         + prefixBytes,
                                     suffixBytes);
        if (comparison < 0) {
            auto next = std::copy(stones, excludedIt, parentKey.stones);
            std::copy(excludedIt + 1, stones + key.numStones(), next);
            smallestTransform = (TransformType)trans;
        }
    }
    return smallestTransform;
}

bool checkOverwrite(const DBRecord &oldRecord,
                    const DBRecord &newRecord,
                    OverwriteRule   owRule,
                    int             exactBias,
                    int             depthBoundBias)
{
    // Always overwrite null record (default constructed)
    if (oldRecord.isNull())
        return true;

    switch (owRule) {
    default:
    case OverwriteRule::Disabled: return false;
    case OverwriteRule::Always: return true;
    case OverwriteRule::BetterLabel: return labelCompare(newRecord.label, oldRecord.label) > 0;
    case OverwriteRule::BetterValue: {
        int labelResult = labelCompare(newRecord.label, oldRecord.label);
        return labelResult > 0
               || labelResult == 0 && isDeterminedLabel(oldRecord.label)
                      && mateRank(newRecord) > mateRank(oldRecord);
    }
    case OverwriteRule::BetterDepthBound: {
        int labelResult = labelCompare(newRecord.label, oldRecord.label);
        return labelResult > 0
               || labelResult == 0 && !isDeterminedLabel(oldRecord.label)
                      && depthBoundRank(newRecord, exactBias, depthBoundBias)
                             >= depthBoundRank(oldRecord, exactBias, depthBoundBias)
                                    + depthBoundBias;
    }
    case OverwriteRule::BetterValueDepthBound: {
        int labelResult = labelCompare(newRecord.label, oldRecord.label);
        return labelResult > 0
               || labelResult == 0
                      && (isDeterminedLabel(oldRecord.label)
                              ? mateRank(newRecord) > mateRank(oldRecord)
                              : depthBoundRank(newRecord, exactBias, depthBoundBias)
                                    >= depthBoundRank(oldRecord, exactBias, depthBoundBias)
                                           + depthBoundBias);
    }
    }
}

bool checkOverwrite(const DBRecord &oldRecord, const DBRecord &newRecord, OverwriteRule owRule)
{
    return checkOverwrite(oldRecord,
                          newRecord,
                          owRule,
                          DatabaseCfg.search.overwriteExactBias,
                          DatabaseCfg.search.overwriteDepthBoundBias);
}

DBClient::DBClient(DBStorage   &storage,
                   DBRecordMask recordMask,
                   size_t       dbCacheSize,
                   size_t       dbRecordCacheSize)
    : storage(storage)
    , mask(recordMask)
    , dbCache(std::max<size_t>(dbCacheSize, 1))
    , dbRecordCache(std::max<size_t>(dbRecordCacheSize, 1))
{}

DBClient::~DBClient()
{
    for (auto &[hashKey, entryCache] : dbCache)
        writeBackIfDirty(entryCache);
}

bool DBClient::query(const Board &board, Rule rule, DBRecord &record)
{
    HashKey hashKey = board.zobristKey();

    // Try find this record in dbRecordCache
    auto &[cachedHashKey, cachedRecord] = dbRecordCache[hashKey];
    if (cachedHashKey == hashKey)
        return record = cachedRecord, true;

    // Try find this database entry in dbCache
    auto entryCache = dbCache.get(hashKey);
    if (entryCache)
        return record = entryCache->record, true;

    // Read record from storage and save it in record cache
    DBKey dbKey = constructDBKey(board, rule);
    if (storage.get(dbKey, record, mask)) {
        // Save a new entry cache in dbCache
        dbCache.put(hashKey, EntryCache {dbKey, record, false}, evictedEntryCollector());

        // Save a new record cache in dbRecordCache
        dbRecordCache[hashKey] = std::make_pair(hashKey, record);

        return true;
    }

    return false;
}

bool canPlayDatabasePass(const Board &board)
{
    return board.passMoveCount() < board.cellCount()
           && (board.ply() == 0 || board.getLastMove() != Pos::PASS);
}

std::vector<std::pair<Pos, DBRecord>>
DBClient::queryChildren(const Board &board, Rule rule, bool includePass)
{
    DBRecord record;

    std::vector<std::pair<Pos, DBRecord>> childRecords;
    FOR_EVERY_EMPTY_POS(&board, pos)
    {
        if (rule == RENJU && board.sideToMove() == BLACK && board.checkForbiddenPoint(pos))
            continue;

        ScopedRuleMove probe(board, rule, pos);
        if (query(board, rule, record))
            childRecords.emplace_back(pos, record);
    }
    if (includePass && canPlayDatabasePass(board)) {
        ScopedRuleMove probe(board, rule, Pos::PASS);
        if (query(board, rule, record))
            childRecords.emplace_back(Pos::PASS, record);
    }
    return childRecords;
}

std::vector<std::pair<Pos, std::string>> DBClient::queryBoardTexts(const Board &board, Rule rule)
{
    DBRecord record;
    if (!query(board, rule, record))
        return {};

    // Get the list of all canonical positions with board texts
    auto canonicalPosAndTexts = record.getAllBoardTexts();
    if (canonicalPosAndTexts.empty())
        return {};

    // Sort the list by canonical pos in ascending order
    std::sort(canonicalPosAndTexts.begin(),
              canonicalPosAndTexts.end(),
              [](const auto &lhs, const auto &rhs) { return int(lhs.first) < int(rhs.first); });

    // Get the list of all empty positions
    std::vector<Pos> emptyPosList;
    FOR_EVERY_EMPTY_POS(&board, pos)
    {
        if (rule == RENJU && board.sideToMove() == BLACK && board.checkForbiddenPoint(pos))
            continue;
        emptyPosList.push_back(pos);
    }

    // Find the smallest canonical pos considering symmetries to query board text
    TransformType parentTrans;
    DBKey         parentKey = constructDBKey(board, rule, &parentTrans);
    CanonicalPosMapper mapToCanonicalPos(parentKey, board.size(), parentTrans);

    // Map all empty pos into canonical pos, and get their board text
    std::vector<std::pair<Pos, std::string>> childBoardTexts;
    for (Pos pos : emptyPosList) {
        Pos canonicalPos = mapToCanonicalPos(pos);

        // Find the board text of this canonical pos
        auto itBegin = std::lower_bound(
            canonicalPosAndTexts.begin(),
            canonicalPosAndTexts.end(),
            canonicalPos,
            [](const auto &lhs, const Pos &rhs) { return int(lhs.first) < int(rhs); });
        auto itEnd = std::upper_bound(
            canonicalPosAndTexts.begin(),
            canonicalPosAndTexts.end(),
            canonicalPos,
            [](const Pos &lhs, const auto &rhs) { return int(lhs) < int(rhs.first); });
        if (itBegin < itEnd)
            childBoardTexts.emplace_back(pos, std::string {itBegin->second});
    }

    return childBoardTexts;
}

void DBClient::setBoardText(const Board &board, Rule rule, Pos pos, std::string text)
{
    if (pos == Pos::PASS || !board.isLegal(pos))
        return;

    DBRecord record {};
    bool     exists = query(board, rule, record);

    // Find the smallest canonical pos considering symmetries to set board text
    TransformType parentTrans;
    DBKey         parentKey    = constructDBKey(board, rule, &parentTrans);
    Pos           canonicalPos = CanonicalPosMapper(parentKey, board.size(), parentTrans)(pos);

    record.setBoardText(canonicalPos, text);
    if (record.text.size() > MaxRecordTextLength)
        throw std::length_error("Board annotation not saved: the resulting record is "
                                + std::to_string(record.text.size())
                                + " bytes, over the 65,530-byte limit.");
    bool hasText = !record.boardText(canonicalPos).empty();
    if (!exists && !hasText)
        return;

    if (hasText) {
        ScopedRuleMove probe(board, rule, pos);
        DBRecord       childRecord;
        // The annotation belongs to the parent; its missing child is a scaffold.
        if (!query(board, rule, childRecord))
            save(board, rule, DBRecord {}, OverwriteRule::Always);
    }

    if (record.isNull() && !record.text.empty())
        record.label = LABEL_NONE;
    save(board, rule, record, OverwriteRule::Always);
}

bool DBClient::save(const Board &board, Rule rule, const DBRecord &record, OverwriteRule owRule)
{
    DBKey   dbKey;
    HashKey hashKey   = board.zobristKey();
    bool    overwrite = owRule == OverwriteRule::Always
                     || owRule != OverwriteRule::Disabled && !(mask & RECORD_MASK_LVDB);

    // Try find this database entry in dbCache
    if (auto entryCache = dbCache.get(hashKey); entryCache) {
        if (overwrite || checkOverwrite(entryCache->record, record, owRule)) {
            entryCache->record = record;
            entryCache->dirty  = true;

            dbRecordCache[hashKey] = std::make_pair(hashKey, record);
            return true;
        }
        else
            return false;
    }

    // Skip record fetch if we already know that we are going to overwrite it
    if (overwrite) {
        dbKey = constructDBKey(board, rule);
    }
    // Get record from dbRecordCache or dbStorage, as we need to check overwrite condition
    else {
        auto &[cachedHashKey, cachedRecord] = dbRecordCache[hashKey];
        if (cachedHashKey == hashKey) {
            overwrite = checkOverwrite(cachedRecord, record, owRule);
            if (overwrite)
                dbKey = constructDBKey(board, rule);
        }
        else {
            dbKey = constructDBKey(board, rule);
            DBRecord oldRecord;

            // Query record from dbStorage first
            if (storage.get(dbKey, oldRecord))
                overwrite = checkOverwrite(oldRecord, record, owRule);
            else  // Always overwrite if record does not exist
                overwrite = true;
        }
    }

    if (overwrite) {
        dbCache.put(hashKey, EntryCache {dbKey, record, true}, evictedEntryCollector());
        dbRecordCache[hashKey] = std::make_pair(hashKey, record);
        return true;
    }
    else
        return false;
}

void DBClient::del(const Board &board, Rule rule)
{
    HashKey hashKey = board.zobristKey();

    // First remove record cache from dbRecordCache if exists
    auto &[cachedHashKey, cachedRecord] = dbRecordCache[hashKey];
    if (cachedHashKey == hashKey)
        cachedHashKey = DBRecordCache::NullKey;

    // Iterate all parent keys of the deleted key, to remove its board text
    auto deleteParentBoardText = [&](const DBKey    &parentKey,
                                     const StonePos &stonePos,
                                     TransformType   parentTransform) -> bool {
        DBRecord parentRecord;
        if (storage.get(parentKey, parentRecord, RECORD_MASK_TEXT)) {
            Pos pos          = Pos {stonePos.x, stonePos.y};
            Pos canonicalPos = CanonicalPosMapper(parentKey, board.size(), parentTransform)(pos);

            // Delete parent record's board text if found
            if (!parentRecord.boardText(canonicalPos).empty()) {
                parentRecord.setBoardText(canonicalPos, {});
                storage.set(parentKey, parentRecord, RECORD_MASK_TEXT);
            }
        }
        return false;
    };

    // Try find this database entry in dbCache
    if (auto entryCache = dbCache.get(hashKey); entryCache) {
        storage.del(entryCache->key);
        iterateParentKeys(entryCache->key, deleteParentBoardText);
        dbCache.remove(hashKey);
    }
    else {
        DBKey dbKey = constructDBKey(board, rule);
        storage.del(dbKey);
        iterateParentKeys(dbKey, deleteParentBoardText);
    }
}

void DBClient::delChildren(const Board                       &board,
                           Rule                               rule,
                           std::function<DelType(DBRecord &)> deleteFilter,
                           BranchScope                        scope)
{
    sync();  // clear all cached records first

    // Filtered sweeps follow stored chains in the requested scope. IncludePass
    // settles each twin pair before propagating retained gateways; see
    // sweepDeleteChildren for the parent and callback rules.
    sweepDeleteChildren(storage, constructDBKey(board, rule), deleteFilter, true, scope);

    DBRecord parentRecord;
    if (query(board, rule, parentRecord)) {
        parentRecord.clearAllBoardText();
        save(board, rule, parentRecord, OverwriteRule::Always);
    }
}

void DBClient::sync(bool clearCache)
{
    for (auto &[hashKey, entryCache] : dbCache) {
        writeBackIfDirty(entryCache);
        entryCache.dirty = false;
    }

    if (clearCache) {
        // Clear all cache as records in dbStorage might be newer
        dbCache.clear();
        dbRecordCache.clear();
    }
}

}  // namespace Database

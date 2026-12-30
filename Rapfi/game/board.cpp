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

#include "board.h"

#include "../config.h"
#include "../core/iohelper.h"
#include "../core/math.h"
#include "../core/pos.h"
#include "../eval/evaluator.h"
#include "../eval/scoretables.h"
#include "../search/searchthread.h"
#include "scopedmove.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <iomanip>
#include <simde/x86/avx2.h>
#include <sstream>

namespace {

// Pack empty neighbors in (signed distance, direction) order. This determines which
// tactical move survives in lastPattern4 when several cells match on the same ply.
template <int L>
uint64_t emptyWindows(const uint64_t (&bitKey)[4])
{
    // A cell is empty iff both occupancy bits are set. Interleave the directions in
    // nibbles, one per distance. The newly occupied center drops out automatically.
    static_assert(L == 4 || L == 5);
    constexpr uint64_t lane       = L == 4 ? 0x111111111ULL : 0x11111111111ULL;
    uint64_t           candidates = 0;
    for (int dir = 0; dir < 4; ++dir) {
        const uint32_t cells = uint32_t(bitKey[dir] >> (2 * L));
#if defined(USE_BMI2) && (defined(__x86_64__) || defined(_M_X64))
        // Deposit each pair into a separate nibble and keep only its low bit.
        candidates |= (_pdep_u64(cells & (cells >> 1), 3 * lane) & lane) << dir;
#else
        // Expand one bit per pair to one per nibble, from the largest groups down.
        uint64_t empty = cells & (cells >> 1) & 0x555555U;
        empty          = (empty | (empty << 16)) & 0x005500005555ULL;
        empty          = (empty | (empty << 8)) & 0x005500550055ULL;
        empty          = (empty | (empty << 4)) & 0x050505050505ULL;
        candidates |= ((empty | (empty << 2)) & lane) << dir;
#endif
    }

    return candidates;
}

#if defined(USE_BMI2)
// One 16-entry PCODE row for the three unchanged directions. The changed direction
// has been rotated to the low byte. Its nibble selects a column in operator[].
template <Rule R, Color C>
struct PCodeRow
{
    uint32_t offset;

    explicit PCodeRow(uint32_t rotated)
    {
        static_assert(PATTERN_NB == 16 && DEAD == 0 && F5 == 15);
        // Obtain the nibble mask from Pattern2x instead of assuming bit-field order.
        constexpr Pattern2x fields = C == BLACK ? Pattern2x {F5, DEAD} : Pattern2x {DEAD, F5};
        uint8_t             mask;
        std::memcpy(&mask, &fields, sizeof(mask));
        offset = _pext_u32(rotated, mask * 0x01010100U) * PATTERN_NB;
    }

    PatternConfig::PCodeP4 operator[](Pattern p) const
    {
        // Read the table's object representation at a linear index. Flattening an
        // inner array via pointer arithmetic would run past that subarray.
        const auto            &table = PatternConfig::pcodeTable<R, C>();
        const auto            *bytes = reinterpret_cast<const unsigned char *>(&table);
        PatternConfig::PCodeP4 result;
        std::memcpy(&result, bytes + sizeof(result) * (offset + p), sizeof(result));
        return result;
    }
};
#endif

// Compare the packed pair against all bins at once. The low half classifies black's low
// nibble, and the high half classifies white's high nibble. A match contributes -1.
simde__m256i patternMatches(uint8_t pair)
{
    const auto masks = simde_mm256_set_m128i(simde_mm_set1_epi8(-16), simde_mm_set1_epi8(15));
    alignas(32) static constexpr uint8_t bins[32] = {
        0, 1,  2,  3,  4,  5,  6,  7,   8,   9,   10,  11,  12,  13,  14,  15,
        0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240,
    };
    return simde_mm256_cmpeq_epi8(
        simde_mm256_and_si256(simde_mm256_set1_epi8(int8_t(pair)), masks),
        simde_mm256_load_si256(reinterpret_cast<const simde__m256i *>(bins)));
}

void publishPatternCounts(uint16_t (&counts)[PATTERN4_NB],
                          const uint16_t (&parent)[PATTERN4_NB],
                          simde__m128i delta)
{
    // Widen the two ends of the array separately.
    // The overlapping lanes read the immutable parent and therefore produce identical totals.
    static_assert(8 <= PATTERN4_NB && PATTERN4_NB <= 16);
    constexpr int tail  = PATTERN4_NB - 8;
    const auto    first = simde_mm_cvtepi8_epi16(delta);
    const auto    last  = simde_mm_cvtepi8_epi16(simde_mm_srli_si128(delta, tail));
    const auto    add   = [](uint16_t *out, const uint16_t *in, simde__m128i d) {
        const auto previous = simde_mm_loadu_si128(reinterpret_cast<const simde__m128i *>(in));
        simde_mm_storeu_si128(reinterpret_cast<simde__m128i *>(out),
                              simde_mm_add_epi16(previous, d));
    };
    add(counts, parent, first);
    add(counts + tail, parent + tail, last);
}

/// Recompute the Pattern4 histogram by scanning every empty cell and check it against the
/// incrementally-maintained p4Count in the current StateInfo. Also cross-checks the empty-cell
/// bitboard against the move counters. Debug-only consistency assertion.
bool checkP4(const Board *board)
{
    // Every playable cell is either empty or holds a stone (passes occupy none), so the empty
    // bitboard's population must equal the playable cells minus the stones placed.
    if (board->emptyCells().count() != board->cellCount() - board->nonPassMoveCount())
        return false;

    int p4[SIDE_NB][PATTERN4_NB] = {0};
    FOR_EVERY_EMPTY_POS(board, pos)
    {
        p4[BLACK][board->pattern4(pos, BLACK)]++;
        p4[WHITE][board->pattern4(pos, WHITE)]++;
    }
    for (Color c : {BLACK, WHITE})
        for (Pattern4 i = FORBID; i < PATTERN4_NB; i = Pattern4(i + 1)) {
            if (p4[c][i] != board->stateInfo().p4Count[c][i])
                return false;
        }
    return true;
}

}  // namespace

Board::Board(int boardSize) : Board(boardSize, Config::GeneralCfg.defaultCandidateRange) {}

Board::Board(int boardSize, CandidateRange candRange)
    : boardSize(boardSize)
    , boardCellCount(boardSize * boardSize)
    , moveCount(0)
    , passCount {0, 0}
    , currentSide(BLACK)
    , currentZobristKey(0)
    , evaluator_(nullptr)
    , thisThread_(nullptr)
{
    assert(0 < boardSize && boardSize <= MAX_BOARD_SIZE);
    // One extra slot for the initial (pre-move) ply; *2 leaves room for pass moves on top of the
    // at-most-boardCellCount stone moves.
    stateInfos   = std::make_unique<StateInfo[]>(1 + boardCellCount * 2);
    moveRestores = std::make_unique<MoveRestore[]>(1 + boardCellCount * 2);
    candJournal  = std::make_unique<CandJournalEntry[]>(CAND_JOURNAL_CAPACITY);
    journalTop   = 0;

    // Set candidate range of the board. FULL_BOARD yields a null table (every empty cell is a
    // candidate, seeded once in newGame).
    CandidateRangeInfo info = candidateRangeInfo(candRange);
    candidateRange          = info.offsetCount ? candRange : CandidateRange::FULL_BOARD;
    candAreaExpandDist      = info.expandDist;
    candStencil.build(info.offsets, info.offsetCount);
}

Board::Board(const Board &other, Search::SearchThread *thread)
    : boardSize(other.boardSize)
    , boardCellCount(other.boardCellCount)
    , stateInfos(std::make_unique<StateInfo[]>(1 + boardCellCount * 2))
    , moveRestores(std::make_unique<MoveRestore[]>(1 + boardCellCount * 2))
    , candJournal(std::make_unique<CandJournalEntry[]>(CAND_JOURNAL_CAPACITY))
    , evaluator_(thread ? thread->evaluator.get() : nullptr)
    , thisThread_(thread)
{
    copyPositionFrom(other);
}

void Board::copyPositionFrom(const Board &other, bool allowContinuation)
{
    assert(boardSize == other.boardSize);
    // Check the old root before overwriting its ordered history with the incoming position.
    const bool continued =
        allowContinuation && evaluator_ && evaluator_->tryContinueRoot(*this, other);
    if (this != &other)
        copyPositionData(other);
    if (evaluator_ && !continued)
        evaluator_->syncWithBoard(*this);
}

void Board::copyPositionData(const Board &other)
{
    assert(boardSize == other.boardSize);

    moveCount          = other.moveCount;
    passCount[BLACK]   = other.passCount[BLACK];
    passCount[WHITE]   = other.passCount[WHITE];
    currentSide        = other.currentSide;
    currentZobristKey  = other.currentZobristKey;
    candidateRange     = other.candidateRange;
    candAreaExpandDist = other.candAreaExpandDist;
    candStencil        = other.candStencil;
    std::memcpy(pattern2xs, other.pattern2xs, sizeof(pattern2xs));
    std::copy_n(other.pattern4x2, FULL_BOARD_CELL_COUNT, pattern4x2);
    std::copy_n(other.bitKey0, arraySize(bitKey0), bitKey0);
    std::copy_n(other.bitKey1, arraySize(bitKey1), bitKey1);
    std::copy_n(other.bitKey2, arraySize(bitKey2), bitKey2);
    std::copy_n(other.bitKey3, arraySize(bitKey3), bitKey3);
    onBoardBB = other.onBoardBB;
    emptyBB   = other.emptyBB;

    // State includes ply zero. Each move owns the restore record at its parent ply.
    std::copy_n(other.stateInfos.get(), 1 + moveCount, stateInfos.get());
    std::copy_n(other.moveRestores.get(), moveCount, moveRestores.get());

    candidatesBB = other.candidatesBB;
    journalTop   = other.journalTop;
    std::copy_n(other.candJournal.get(), other.journalTop, candJournal.get());
}

template <Rule R>
void Board::newGame()
{
    // Reset to an empty board, then compute every empty cell's patterns from scratch once;
    // all later positions are reached incrementally through move()/undo(). Wall cells' array
    // entries stay zero forever — required for the pre-legality frozen reads.
    std::memset(pattern2xs, 0, sizeof(pattern2xs));
    std::memset(pattern4x2, 0, sizeof(pattern4x2));
    std::fill_n(bitKey0, arraySize(bitKey0), 0);
    std::fill_n(bitKey1, arraySize(bitKey1), 0);
    std::fill_n(bitKey2, arraySize(bitKey2), 0);
    std::fill_n(bitKey3, arraySize(bitKey3), 0);
    onBoardBB.zero();
    emptyBB.zero();
    candidatesBB.zero();
    journalTop = 0;

    // Init board state to empty
    moveCount         = 0;
    passCount[BLACK]  = 0;
    passCount[WHITE]  = 0;
    currentSide       = BLACK;
    currentZobristKey = Hash::zobrist[BLACK][FULL_BOARD_CELL_COUNT - 1];
    for (Pos i = Pos::FULL_BOARD_START; i < Pos::FULL_BOARD_END; i++) {
        if (!i.isInBoard(boardSize, boardSize))
            continue;

        // Seed empty cells with both color bits set (encoding 11); walls keep 00. Placing a stone
        // later toggles one bit, leaving the opposite color's bit set (black 10, white 01).
        setBitKey(i, BLACK);
        setBitKey(i, WHITE);
        onBoardBB.set(i);
        emptyBB.set(i);
    }

    // Initialize the first ply. The memset also anchors its empty candidate journal.
    StateInfo &st = stateInfos[moveCount];
    std::memset(&st, 0, sizeof(StateInfo));

    Value valueBlack = VALUE_ZERO;
    FOR_EVERY_POSITION(this, pos)
    {
        Pattern2x *p2x = pattern2xs[pos];
        for (int dir = 0; dir < 4; dir++) {
            p2x[dir] = PatternConfig::lookupPattern<R>(getKeyAt<R>(pos, dir));
            assert(p2x[dir].patBlack <= F1 && p2x[dir].patWhite <= F1);
        }

        PatternConfig::PCodeP4 cpBlack =
            PatternConfig::pcodeTable<R, BLACK>()[p2x[0].patBlack][p2x[1].patBlack][p2x[2].patBlack]
                                                 [p2x[3].patBlack];
        PatternConfig::PCodeP4 cpWhite =
            PatternConfig::pcodeTable<R, WHITE>()[p2x[0].patWhite][p2x[1].patWhite][p2x[2].patWhite]
                                                 [p2x[3].patWhite];
        Pattern4 p4Black = cpBlack.pattern4();
        Pattern4 p4White = cpWhite.pattern4();
        pattern4x2[pos]  = packP4Pair(p4Black, p4White);
        st.p4Count[BLACK][p4Black]++;
        st.p4Count[WHITE][p4White]++;
        valueBlack += Evaluation::getValueBlack(R, cpBlack.pcode(), cpWhite.pcode());
    }
    st.valueBlack = valueBlack;
    st.candArea   = CandArea();

    // For full board candidate range, we manually set all empty cells to candidates.
    if (candidateRange == CandidateRange::FULL_BOARD)
        expandCandArea(centerPos(), size() / 2, 0);

    assert(checkP4(this));

    // Reset evaluator state to empty board
    if (evaluator_)
        evaluator_->initEmptyBoard();
}

template void Board::newGame<FREESTYLE>();
template void Board::newGame<STANDARD>();
template void Board::newGame<RENJU>();

template <Rule R, Board::MoveType MT>
void Board::move(Pos pos)
{
    constexpr bool UpdateEvaluator = MT == MoveType::NORMAL || MT == MoveType::NO_CLASSICAL;

    // A pass copies the previous ply unchanged apart from the side to move and pass counter.
    if (UNLIKELY(pos == Pos::PASS)) {
        assert(passMoveCount() < cellCount());

        StateInfo &st   = stateInfos[++moveCount];
        st              = stateInfos[moveCount - 1];
        st.lastMove     = Pos::PASS;
        st.journalStart = journalTop;

        passCount[currentSide]++;
        currentSide = ~currentSide;

        // after move evaluator update
        if (UpdateEvaluator && evaluator_)
            evaluator_->afterPass(*this);
        return;
    }

    assert(pos.valid());
    assert(isEmpty(pos));

    // before move evaluator update
    if (UpdateEvaluator && evaluator_)
        evaluator_->beforeMove(*this, pos);

    MoveRestore &restore = moveRestores[moveCount];
    StateInfo   &st      = stateInfos[++moveCount];
    st                   = stateInfos[moveCount - 1];
    st.lastMove          = pos;
    st.journalStart      = journalTop;
    st.candArea.expand(pos, boardSize, candAreaExpandDist);

    currentZobristKey ^= Hash::zobrist[currentSide][pos];
    flipBitKey(pos, currentSide);
    emptyBB.clear(pos);

    static_assert(8 * PatternConfig::HalfLineLen<R> + 1 <= INT8_MAX);
    auto  histogram                  = simde_mm256_setzero_si256();
    Value deltaValueBlack            = VALUE_ZERO;
    int   f4CountBeforeMove[SIDE_NB] = {p4Count(BLACK, B_FLEX4), p4Count(WHITE, B_FLEX4)};
    int   restoreIdx                 = 0;

    // Align each line to the window centered L cells before the new stone.
    constexpr int  L         = PatternConfig::HalfLineLen<R>;
    int            x         = pos.x() + BOARD_BOUNDARY;
    int            y         = pos.y() + BOARD_BOUNDARY;
    const uint64_t bitKey[4] = {
        rotr(bitKey0[y], 2 * (x - 2 * L)),
        rotr(bitKey1[x], 2 * (y - 2 * L)),
        rotr(bitKey2[x + y], 2 * (x - 2 * L)),
        rotr(bitKey3[FULL_BOARD_SIZE - 1 - x + y], 2 * (x - 2 * L)),
    };

    static constexpr auto offsets = [] {
        std::array<int, (2 * L + 1) * 4> result {};
        for (int i = -L; i <= L; ++i)
            for (int dir = 0; dir < 4; ++dir)
                result[(i + L) * 4 + dir] = DIRECTION[dir] * i;
        return result;
    }();

    uint64_t candidates = emptyWindows<L>(bitKey);
    while (candidates) {
        const int      index  = pop_lsb(candidates);
        const int      dir    = index & 3;
        const uint64_t window = bitKey[dir] >> (2 * (index / 4));
        const Pos      posi {int16_t(int(pos) + offsets[index])};
        assert(emptyBB.test(posi));

        Pattern2x      *p2x    = pattern2xs[posi];
        const Pattern2x oldP2x = p2x[dir];
        const Pattern2x newP2x = PatternConfig::lookupPattern<R>(window);
        const uint8_t   p4Pair = pattern4x2[posi];

        // Without classical scoring, recomputing a matching line in temporary
        // searches can cost less than branching on each pattern change.
        if (MT != MoveType::NO_CLASSICAL && MT != MoveType::NO_EVAL && newP2x == oldP2x) {
            // An unchanged two-color line pattern leaves pcode, Pattern4 and evaluation
            // unchanged, so it needs no restore entry. Preserve the full path's
            // lastPattern4Move refresh for tactical patterns.
            if (UNLIKELY((p4Pair & 0xF) >= C_BLOCK4_FLEX3 || (p4Pair >> 4) >= C_BLOCK4_FLEX3)) {
                st.setLastPattern4(BLACK, Pattern4(p4Pair & 0xF), posi);
                st.setLastPattern4(WHITE, Pattern4(p4Pair >> 4), posi);
            }
            continue;
        }

        // Save the destination with both old pattern bytes for a linear replay in undo.
        static_assert(FULL_BOARD_CELL_COUNT * 4 <= 1u << 16);
        restore.cells[restoreIdx++] = {uint16_t(int(posi) * 4 + dir), oldP2x, p4Pair};

        // PCODE rows are order-independent, so index them with the changed direction
        // last: the three unchanged directions give one base row per color, and the old
        // and new entries are two loads from that same 16-entry row. The fused entries
        // already carry their Pattern4, so no dependent PATTERN4-by-pcode load is needed
        // (renju black reads the forbid-marking table variant).
#if defined(USE_BMI2)
        uint32_t packed;
        std::memcpy(&packed, p2x, sizeof(packed));
        const unsigned           shift   = 8 * dir;
        const uint32_t           rotated = (packed >> shift) | (packed << ((32 - shift) & 31));
        const PCodeRow<R, BLACK> rowBlack(rotated);
        const PCodeRow<R, WHITE> rowWhite(rotated);
#else
        const int                     d1 = (dir + 1) & 3, d2 = (dir + 2) & 3, d3 = (dir + 3) & 3;
        const PatternConfig::PCodeP4 *rowBlack =
            PatternConfig::pcodeTable<R, BLACK>()[p2x[d1].patBlack][p2x[d2].patBlack]
                                                 [p2x[d3].patBlack];
        const PatternConfig::PCodeP4 *rowWhite =
            PatternConfig::pcodeTable<R, WHITE>()[p2x[d1].patWhite][p2x[d2].patWhite]
                                                 [p2x[d3].patWhite];
#endif
        p2x[dir] = newP2x;

        PatternConfig::PCodeP4 cpBlack = rowBlack[newP2x.patBlack];
        PatternConfig::PCodeP4 cpWhite = rowWhite[newP2x.patWhite];

        if constexpr (MT == MoveType::NORMAL || MT == MoveType::NO_EVALUATOR) {
            // Cell values are not cached: rebuild the pre-move value from the old
            // pcodes (same-row loads) so the incremental sum stays bit-identical.
            deltaValueBlack += Evaluation::getValueBlack(R, cpBlack.pcode(), cpWhite.pcode())
                               - Evaluation::getValueBlack(R,
                                                           rowBlack[oldP2x.patBlack].pcode(),
                                                           rowWhite[oldP2x.patWhite].pcode());
        }

        Pattern4      p4Black = cpBlack.pattern4();
        Pattern4      p4White = cpWhite.pattern4();
        const uint8_t newPair = packP4Pair(p4Black, p4White);
        histogram             = simde_mm256_add_epi8(
            histogram,
            simde_mm256_sub_epi8(patternMatches(p4Pair), patternMatches(newPair)));
        pattern4x2[posi] = newPair;

        st.setLastPattern4(BLACK, p4Black, posi);
        st.setLastPattern4(WHITE, p4White, posi);
    }
    restore.count = uint8_t(restoreIdx);

    // The placed cell is no longer empty: drop its own (now stale) value and p4 contributions
    // that were folded in above. Its pattern2x entries are frozen at their valid empty-cell
    // state (the walk skips i == 0), so the stale value is rebuilt from its pcodes.
    if constexpr (MT == MoveType::NORMAL || MT == MoveType::NO_EVALUATOR) {
        const auto [pcodeBlack, pcodeWhite] = pcodePair(pos);
        st.valueBlack += deltaValueBlack - Evaluation::getValueBlack(R, pcodeBlack, pcodeWhite);
    }
    const StateInfo &parent = stateInfos[moveCount - 1];
    histogram               = simde_mm256_add_epi8(histogram, patternMatches(pattern4x2[pos]));
    publishPatternCounts(st.p4Count[BLACK],
                         parent.p4Count[BLACK],
                         simde_mm256_castsi256_si128(histogram));
    publishPatternCounts(st.p4Count[WHITE],
                         parent.p4Count[WHITE],
                         simde_mm256_extracti128_si256(histogram, 1));

    if (MT != MoveType::NO_EVAL_MULTI)
        currentSide = ~currentSide;

    assert(checkP4(this));
    assert(restoreIdx <= int(arraySize(restore.cells)));

    // Mark the new stone's candidate neighborhood in the board-level candidate bitboard,
    // journaling the 0->1 transitions so undo() can rewind them.
    Bitboard::forEachStencilWord(candStencil, pos, [this](int w, uint64_t bits) {
        setCandidateBits(w, bits);
    });

    // If this move is what first created a flex four for a side, remember it as that side's
    // flex-four attack move (used by the four-defence move generator).
    for (Color c : {BLACK, WHITE}) {
        if (!f4CountBeforeMove[c] && p4Count(c, B_FLEX4))
            st.lastFlex4AttackMove[c] = pos;
    }

    // after move evaluator update
    if (UpdateEvaluator && evaluator_)
        evaluator_->afterMove(*this, pos);
}

template void Board::move<FREESTYLE, Board::MoveType::NORMAL>(Pos pos);
template void Board::move<FREESTYLE, Board::MoveType::NO_CLASSICAL>(Pos pos);
template void Board::move<FREESTYLE, Board::MoveType::NO_EVAL>(Pos pos);
template void Board::move<STANDARD, Board::MoveType::NORMAL>(Pos pos);
template void Board::move<STANDARD, Board::MoveType::NO_CLASSICAL>(Pos pos);
template void Board::move<STANDARD, Board::MoveType::NO_EVAL>(Pos pos);
template void Board::move<RENJU, Board::MoveType::NORMAL>(Pos pos);
template void Board::move<RENJU, Board::MoveType::NO_CLASSICAL>(Pos pos);
template void Board::move<RENJU, Board::MoveType::NO_EVAL>(Pos pos);

template <Rule R, Board::MoveType MT>
void Board::undo()
{
    constexpr bool UpdateEvaluator = MT == MoveType::NORMAL || MT == MoveType::NO_CLASSICAL;

    assert(moveCount > 0);
    Pos lastPos = getLastMove();

    // Rewind this ply's candidate-bit transitions (XOR clears exactly the bits that went
    // 0->1 at this ply; disjointness makes order irrelevant). Passes need this too:
    // expandCandArea may have appended entries on a pass ply.
    {
        const StateInfo &dying = stateInfos[moveCount];
        for (uint32_t j = journalTop; j-- > dying.journalStart;)
            candidatesBB.words[candJournal[j].wordIdx] ^= candJournal[j].delta;
        journalTop = dying.journalStart;
    }

    // Undoing a pass just restores the side to move and pass counter.
    if (UNLIKELY(lastPos == Pos::PASS)) {
        currentSide = ~currentSide;
        assert(passCount[currentSide] > 0);
        passCount[currentSide]--;
        moveCount--;

        // after undo evaluator update
        if (UpdateEvaluator && evaluator_)
            evaluator_->afterUndoPass(*this);
        return;
    }

    // before undo evaluator update
    if (UpdateEvaluator && evaluator_)
        evaluator_->beforeUndo(*this, lastPos);

    if (MT != MoveType::NO_EVAL_MULTI)
        currentSide = ~currentSide;
    assert(get(lastPos) == currentSide);

    flipBitKey(lastPos, currentSide);
    currentZobristKey ^= Hash::zobrist[currentSide][lastPos];
    emptyBB.set(lastPos);

    moveCount--;
    const MoveRestore &restore = moveRestores[moveCount];
    assert(restore.count <= arraySize(restore.cells));
    for (int i = 0; i < restore.count; ++i) {
        const CellRestore &cell = restore.cells[i];
        const Pos          posi {int16_t(cell.target >> 2)};
        assert(emptyBB.test(posi));
        pattern2xs[posi][cell.target & 3] = cell.pattern2x;
        pattern4x2[posi]                  = cell.pattern4Pair;
    }

    assert(checkP4(this));
    // Journal round-trip invariant: the rewind above restored the dying ply's anchor.
    assert(journalTop == stateInfos[moveCount + 1].journalStart);

    // after undo evaluator update
    if (UpdateEvaluator && evaluator_)
        evaluator_->afterUndo(*this, lastPos);
}

template void Board::undo<FREESTYLE, Board::MoveType::NORMAL>();
template void Board::undo<FREESTYLE, Board::MoveType::NO_CLASSICAL>();
template void Board::undo<FREESTYLE, Board::MoveType::NO_EVAL>();
template void Board::undo<STANDARD, Board::MoveType::NORMAL>();
template void Board::undo<STANDARD, Board::MoveType::NO_CLASSICAL>();
template void Board::undo<STANDARD, Board::MoveType::NO_EVAL>();
template void Board::undo<RENJU, Board::MoveType::NORMAL>();
template void Board::undo<RENJU, Board::MoveType::NO_CLASSICAL>();
template void Board::undo<RENJU, Board::MoveType::NO_EVAL>();

bool Board::checkForbiddenPoint(Pos pos) const
{
    // Renju forbids black from playing an overline, a double-four, or a double-three. The pattern
    // tables flag candidates as FORBID, but some are false positives (e.g. a "double three" where
    // one three can only be completed via another forbidden point is not actually forbidden), so
    // overline and double-four are confirmed directly from the line patterns while double-three is
    // verified by placing the stone and counting threes that lead to a genuine win.
    if (pattern4(pos, BLACK) != FORBID)
        return false;

    int winByFour = 0;
    for (int dir = 0; dir < 4; dir++) {
        Pattern p = pattern(pos, BLACK, dir);
        // If this forbidden point is a Overline, it must be a true forbidden point.
        if (p == OL)
            return true;
        // Otherwise if it has at least two Four(B4/F4), it must be a true forbidden point.
        else if (p == B4 || p == B4S || p == F4) {
            if (++winByFour >= 2)
                return true;
        }
    }

    // Check the remaining false-forbidden cases by placing black at pos and recursing. The guards
    // restore the side to move and undo the stone on every exit path of this function. Reads of
    // the probe cell after the ScopedMove return its frozen placement-time patterns (the freeze
    // invariant), which is exactly the pre-placement state this check needs.
    ScopedSwitchSide                                        asBlack(*this, BLACK);
    ScopedMove<Rule::RENJU, Board::MoveType::NO_EVAL_MULTI> probe(*this, pos);

    constexpr int MaxFindDist = 4;
    int           winByThree  = 0;

    for (int dir = 0; dir < 4; dir++) {
        // Only look line that is possible to become a FLEX4 or FIVE
        Pattern p = pattern(pos, BLACK, dir);

        // double three forbidden type
        if (p != F3 && p != F3S)  // p must be one of F3, F3S
            continue;

        auto completesThree = [&](Direction step) {
            Pos posi = pos;
            for (int i = 0; i < MaxFindDist; i++) {
                posi += step;

                Color piece = get(posi);
                if (piece == EMPTY)
                    return pattern4(posi, BLACK) == B_FLEX4 || pattern(posi, BLACK, dir) == F5
                           || (pattern4(posi, BLACK) == FORBID && pattern(posi, BLACK, dir) == F4
                               && !checkForbiddenPoint(posi));
                if (piece != BLACK)
                    break;
            }
            return false;
        };

        if ((completesThree(-1 * DIRECTION[dir]) || completesThree(DIRECTION[dir]))
            && ++winByThree >= 2)
            break;
    }

    return winByThree >= 2;
}

Score Board::score(Rule rule, Pos pos, Color side) const
{
    const auto [pcodeBlack, pcodeWhite] = pcodePair(pos);
    MoveScorePair scoreBlack            = Evaluation::getMoveScorePair(rule, BLACK, pcodeBlack);
    MoveScorePair scoreWhite            = Evaluation::getMoveScorePair(rule, WHITE, pcodeWhite);
    int           score                 = side == BLACK ? scoreBlack.byOwner + scoreWhite.byOpponent
                                                        : scoreWhite.byOwner + scoreBlack.byOpponent;
    return Evaluation::clampMoveScore(score);
}

Pos Board::getLastActualMoveOfSide(Color side) const
{
    assert(side == BLACK || side == WHITE);

    for (int reverseIdx = 0; reverseIdx < moveCount; reverseIdx++) {
        Pos move = getRecentMove(reverseIdx);
        if (move == Pos::PASS)
            continue;
        if (get(move) == side)
            return move;
    }

    return Pos::NONE;
}

Bitboard Board::stencilCandidates() const
{
    if (candidateRange == CandidateRange::FULL_BOARD)
        return emptyBB;

    Bitboard candidates {};
    CandArea area;
    for (int i = 0; i < ply(); ++i) {
        Pos pos = getHistoryMove(i);
        if (pos == Pos::PASS)
            continue;
        area.expand(pos, boardSize, candAreaExpandDist);
        Bitboard::forEachStencilWord(candStencil, pos, [&](int w, uint64_t bits) {
            candidates.words[w] |= bits;
        });
    }
    // SQUARE3_LINE4 can mark cells outside the ordinary bounding box.
    Bitboard result;
    result.buildCandSet(candidates, emptyBB, area);
    return result;
}

void Board::expandCandArea(Pos pos, int fillDist, int lineDist)
{
    StateInfo     &st     = stateInfos[moveCount];
    const CandArea before = st.candArea;
    const uint32_t start  = journalTop;
    int            x = pos.x(), y = pos.y();

    // Grow the bounding box too: FOR_EVERY_CAND_POS masks iteration by candArea, so candidate
    // bits set outside the box would never be visited.
    st.candArea.expand(pos, boardSize, std::max(fillDist, lineDist));

    auto markCandidate = [&](Pos p) {
        if (p >= 0 && p < FULL_BOARD_CELL_COUNT && isEmpty(p))
            setCandidateBits(p >> 6, uint64_t(1) << (p & 63));
    };

    // The four canonical line directions each have a positive and negative ray.
    for (int i = std::max(3, fillDist + 1); i <= lineDist; i++) {
        for (int dir = 0; dir < 4; dir++) {
            markCandidate(pos + DIRECTION[dir] * i);
            markCandidate(pos - DIRECTION[dir] * i);
        }
    }
    for (int xi = -fillDist; xi <= fillDist; xi++) {
        for (int yi = -fillDist; yi <= fillDist; yi++)
            markCandidate(Pos {x + xi, y + yi});
    }

    // A larger box alone can expose previously clipped stencil bits. Both
    // this flag and the box are inherited by move/pass and restored by undo.
    const CandArea &after = st.candArea;
    if (candidateRange != CandidateRange::FULL_BOARD
        && (journalTop != start || before.x0 != after.x0 || before.y0 != after.y0
            || before.x1 != after.x1 || before.y1 != after.y1))
        st.expandedCandidates = true;
}

std::string Board::positionString() const
{
    std::stringstream ss;
    for (int i = 0; i < ply(); i++) {
        Pos pos = getHistoryMove(i);
        if (pos == Pos::PASS)
            ss << "--";
        else
            ss << char('a' + pos.x()) << (1 + pos.y());
    }
    return ss.str();
}

std::string Board::trace(Rule rule) const
{
    std::stringstream ss;
    const StateInfo  &st = stateInfo();

    ss << "Hash: " << std::hex << zobristKey() << std::dec << '\n';
    ss << "Ply: " << ply() << "\n";
    ss << "NonPassCount: " << nonPassMoveCount() << "\n";
    ss << "PassCount[Black]: " << passMoveCountOfSide(BLACK)
       << "  PassCount[White]: " << passMoveCountOfSide(WHITE) << "\n";
    ss << "SideToMove: " << sideToMove() << "\n";
    ss << "LastPos: " << getLastMove() << '\n';
    ss << "Eval[Black]: " << st.valueBlack << '\n';
    ss << "LastP4[Black][A]: " << st.lastPattern4(BLACK, A_FIVE)
       << "  LastP4[White][A]: " << st.lastPattern4(WHITE, A_FIVE) << '\n';
    ss << "LastP4[Black][B]: " << st.lastPattern4(BLACK, B_FLEX4)
       << "  LastP4[White][B]: " << st.lastPattern4(WHITE, B_FLEX4) << '\n';
    ss << "LastP4[Black][C]: " << st.lastPattern4(BLACK, C_BLOCK4_FLEX3)
       << "  LastP4[White][C]: " << st.lastPattern4(WHITE, C_BLOCK4_FLEX3) << '\n';
    ss << "LastF4[Black]: " << st.lastFlex4AttackMove[BLACK]
       << "  LastF4[White]: " << st.lastFlex4AttackMove[WHITE] << '\n';

    auto printBoard = [&](auto &&posTextFunc, int textWidth = 1) {
        FOR_EVERY_POSITION(this, pos)
        {
            int x = pos.x(), y = pos.y();
            if (x != 0 || y != 0)
                ss << ' ';
            if (x == 0 && y != 0)
                ss << '\n';
            posTextFunc(pos);
            if (x == size() - 1)
                ss << ' ' << y + 1;
        }
        ss << '\n';
        for (int x = 0; x < size(); x++)
            ss << std::setw(textWidth) << char(x + 65) << " ";
        ss << '\n';
    };

    auto printPiece = [&](Pos pos) {
        switch (get(pos)) {
        case BLACK: ss << 'X'; break;
        case WHITE: ss << 'O'; break;
        case EMPTY: ss << (isCandidate(pos) ? '*' : '.'); break;
        default: ss << ' '; break;
        }
    };

    ss << "----------------Board----------------\n";
    printBoard(printPiece);

    ss << "----------Pattern4----Black----------\n";
    printBoard([&](Pos pos) {
        if (isEmpty(pos))
            ss << pattern4(pos, BLACK);
        else
            ss << '.';
    });

    ss << "----------Pattern4----White----------\n";
    printBoard([&](Pos pos) {
        if (isEmpty(pos))
            ss << pattern4(pos, WHITE);
        else
            ss << '.';
    });

    ss << "----------Score-------Black----------\n";
    printBoard(
        [&](Pos pos) {
            if (isEmpty(pos))
                ss << std::setw(3) << score(rule, pos, BLACK);
            else {
                ss << '[';
                printPiece(pos);
                ss << ']';
            }
        },
        3);

    ss << "----------Score-------White----------\n";
    printBoard(
        [&](Pos pos) {
            if (isEmpty(pos))
                ss << std::setw(3) << score(rule, pos, WHITE);
            else {
                ss << '[';
                printPiece(pos);
                ss << ']';
            }
        },
        3);

    if (evaluator_) {
        Evaluation::PolicyBuffer policyBuf(boardSize);
        policyBuf.setComputeFlagForAllEmptyCell(*this);

        // Calculate policy for the current side
        evaluator_->evaluatePolicy(*this, policyBuf);

        ss << "----------Policy------Self-----------\n";
        printBoard(
            [&](Pos pos) {
                if (isEmpty(pos))
                    ss << std::setw(4) << policyBuf.score(pos);
                else {
                    ss << " [";
                    printPiece(pos);
                    ss << "]";
                }
            },
            4);

        // Calculate for the opponent side
        {
            ScopedSwitchSide oppoSide(*this, ~sideToMove());
            evaluator_->evaluatePolicy(*this, policyBuf);
        }

        ss << "----------Policy------Oppo-----------\n";
        printBoard(
            [&](Pos pos) {
                if (isEmpty(pos))
                    ss << std::setw(4) << policyBuf.score(pos);
                else {
                    ss << " [";
                    printPiece(pos);
                    ss << "]";
                }
            },
            4);
    }

    return ss.str();
}

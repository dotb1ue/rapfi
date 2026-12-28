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

#include "searchengine.h"

#include "../config.h"
#include "../core/iohelper.h"
#include "../core/utils.h"
#include "../database/dbclient.h"
#include "../database/dbconfig.h"
#include "../database/dbstorage.h"
#include "../eval/evaluator.h"
#include "../game/board.h"
#include "ab/searcher.h"
#include "mcts/searcher.h"
#include "movepick.h"
#include "opening.h"
#include "searcher.h"
#include "searchthread.h"
#ifdef POLICY_TRAINING
    #include "../tuning/policytrace.h"
#endif

#include <algorithm>
#include <unordered_set>

namespace Search {

namespace {

bool isOrdinaryTurn(const SearchEngine &engine, const SearchOptions &opts, bool ponder)
{
#ifdef POLICY_TRAINING
    if (engine.policyTraceSession())
        return false;
#endif
    return !ponder && !opts.analysis && !engine.dbStorage() && !opts.swapable && !opts.balanceMode
           && opts.blockMoves.empty() && opts.multiPV == 1 && opts.strengthLevel == 100;
}

/// Match the played line, including move order and colours on reconstructed boards.
bool followsPreviousMove(const SearchContext &ctx,
                         const Board         &previous,
                         const Board         &next,
                         const SearchOptions &options)
{
    const auto &prev = ctx.options;
    if (prev.rule.rule != options.rule.rule || prev.rule.opRule != options.rule.opRule
        || prev.maxMoves != options.maxMoves || prev.drawResult != options.drawResult
        || previous.size() != next.size() || !previous.ply() || next.ply() != previous.ply() + 2
        || previous.passMoveCount() || next.passMoveCount()
        || previous.sideToMove() != next.sideToMove() || next.sideToMove() != (next.ply() & 1)
        || next.getRecentMove(1) != ctx.bestMove)
        return false;

    for (int i = 0; i < next.ply(); ++i) {
        Pos pos = next.getHistoryMove(i);
        if (next.get(pos) != (i & 1))
            return false;
        // Occupied cells preserve their pre-move patterns. Start cold on a possible
        // Renju foul, including ambiguous double threes, without replaying the game.
        if (options.rule == RENJU && !(i & 1) && next.pattern4(pos, BLACK) == FORBID)
            return false;
        if (i < previous.ply()
            && (previous.getHistoryMove(i) != pos || previous.get(pos) != (i & 1)))
            return false;
    }

    return true;
}

/// Generate the root move list for the main thread from the current board
/// position and options: applies block-move filtering, balance2 move pair
/// expansion, and root symmetry filtering.
void generateRootMoves(SearchThread &th)
{
    const bool balanceTwo = th.options().balanceMode == SearchOptions::BALANCE_TWO;
    Bitboard   candidatesBeforeFirstMove;
    if (balanceTwo)
        candidatesBeforeFirstMove = th.board->candidateIterSet();

    auto addMoveToRootMoves = [&](Pos m) {
        // Ignore blocked moves
        const auto &blockMoves = th.options().blockMoves;
        if (std::find(blockMoves.begin(), blockMoves.end(), m) != blockMoves.end())
            return;

        if (balanceTwo) {
            th.board->move(th.options().rule, m);
            // Generate second move for balance2
            MovePicker movePicker2(th.options().rule,
                                   *th.board,
                                   MovePicker::ExtraArgs<MovePicker::ROOT> {});
            while (Pos m2 = movePicker2()) {
                if (candidatesBeforeFirstMove.test(m2)) {
                    Search::Balance2Move bm {m, m2};
                    th.rootMoves.emplace_back(bm);
                    th.balance2Moves[bm] = th.rootMoves.size() - 1;
                }
            }
            th.board->undo(th.options().rule);
        }
        else {
            th.rootMoves.emplace_back(m);
        }
    };

    // Generate root moves for main search thread
    MovePicker movePicker(th.options().rule,
                          *th.board,
                          MovePicker::ExtraArgs<MovePicker::ROOT> {});
    bool       hadLegalMove = false;
    while (Pos m = movePicker()) {
        hadLegalMove = true;
        addMoveToRootMoves(m);
    }

    // If the picker itself found no legal move (e.g. a forbidden forced
    // defense in Renju), leave the root empty for tryTrivialBestmove().
    if (hadLegalMove && th.rootMoves.empty() && !th.options().blockMoves.empty()) {
        std::unordered_set<Pos> cands;
        FOR_EVERY_CAND_POS(th.board, pos)
        {
            cands.insert(pos);
        }

        const bool checkForbidden = th.options().rule == RENJU && th.board->sideToMove() == BLACK;
        for (const auto &m : cands) {
            if (checkForbidden && th.board->checkForbiddenPoint(m))
                continue;
            addMoveToRootMoves(m);
        }
    }

    // Filter root moves with symmetry (not for balance two)
    if (!balanceTwo) {
        std::vector<Pos> rootMoveList;
        for (const auto &rm : th.rootMoves) {
            rootMoveList.push_back(rm.pv[0]);
        }

        Opening::filterSymmetryMoves(*th.board, rootMoveList);

        if (rootMoveList.size() < th.rootMoves.size()) {
            // Symmetry filtering keeps a stable subsequence, including surviving duplicates.
            auto kept = th.rootMoves.begin();
            auto next = kept;
            for (Pos move : rootMoveList) {
                next = std::find(next, th.rootMoves.end(), move);
                assert(next != th.rootMoves.end());
                if (kept != next)
                    *kept = std::move(*next);
                ++kept;
                ++next;
            }
            th.rootMoves.erase(kept, th.rootMoves.end());
        }
    }
}

const char *DefaultSearcherName = "alphabeta";

}  // namespace

/// Global search engine
SearchEngine Engine;

std::unique_ptr<Searcher> createSearcher(std::string searcherName)
{
    if (searcherName.empty())
        searcherName = DefaultSearcherName;

    upperInplace(searcherName);

    if (searcherName == "ALPHABETA")
        return std::make_unique<AB::ABSearcher>();
    if (searcherName == "MCTS")
        return std::make_unique<MCTS::MCTSSearcher>();

    ERRORL("Unknown search type: " << searcherName
                                   << ", must be one of [alphabeta, mcts]."
                                      " Use alphabeta searcher as default.");
    return std::make_unique<AB::ABSearcher>();
}

DatabaseSearchParams DatabaseSearchParams::captureFromConfig()
{
    const auto          &cfg = Database::DatabaseCfg.search;
    DatabaseSearchParams p;
    p.readonlyMode                  = cfg.readonlyMode;
    p.mandatoryParentWrite          = cfg.mandatoryParentWrite;
    p.queryPly                      = cfg.queryPly;
    p.queryPVIterPerPlyIncrement    = cfg.queryPVIterPerPlyIncrement;
    p.queryNonPVIterPerPlyIncrement = cfg.queryNonPVIterPerPlyIncrement;
    p.queryResultDepthBoundBias     = cfg.queryResultDepthBoundBias;
    p.mateWritePly                  = cfg.mateWritePly;
    p.mateWriteMinStep              = cfg.mateWriteMinStep;
    p.mateWriteMinDepthExact        = cfg.mateWriteMinDepthExact;
    p.mateWriteMinDepthNonExact     = cfg.mateWriteMinDepthNonExact;
    p.pvWritePly                    = cfg.pvWritePly;
    p.pvWriteMinDepth               = cfg.pvWriteMinDepth;
    p.nonPVWritePly                 = cfg.nonPVWritePly;
    p.nonPVWriteMinDepth            = cfg.nonPVWriteMinDepth;
    p.writeValueRange               = cfg.writeValueRange;
    p.exactOverwritePly             = cfg.exactOverwritePly;
    p.nonExactOverwritePly          = cfg.nonExactOverwritePly;
    p.overwriteRule                 = cfg.overwriteRule;
    return p;
}

void SearchContext::reset(const SearchOptions &opts, bool ponder, bool continued)
{
    options                  = opts;
    inPonder                 = ponder;
    continuedTurn            = continued;
    callsCnt                 = 0;
    startPonderAfterThinking = false;
    resultAction             = ActionType::Move;
    bestMove                 = Pos::NONE;
    dbParams                 = DatabaseSearchParams::captureFromConfig();
}

void SearchContext::checkExit(uint32_t elapsedCalls)
{
    // We only check exit condition after a number of calls.
    // This is to avoid expensive calculation in timeup condition checking.
    if (callsCnt > elapsedCalls) {
        callsCnt -= elapsedCalls;
        return;
    }

    // Resets callsCnt
    if (options.maxNodes)
        callsCnt = std::min(1024U, uint32_t(options.maxNodes / 1024U));
    else
        callsCnt = 1024;

    // Do not stop searching in pondering mode
    if (inPonder.load(std::memory_order_relaxed))
        return;

    // Check if we have reached node/time limits
    if (options.maxNodes && engine->nodesSearched() >= options.maxNodes
        || options.timeLimit && engine->searcher()->checkTimeupCondition(timectl)) {
        markPonderingAvailable();
        engine->stopThinking();
    }
}

void SearchContext::markPonderingAvailable()
{
    if (options.pondering && !inPonder.load(std::memory_order_relaxed))
        startPonderAfterThinking.store(true, std::memory_order_relaxed);
}

void SearchEngine::runOnAllThreads(std::function<void(SearchThread &)> task, bool includeSelf)
{
    if (!task)
        return;

    // Run task in non-main threads
    for (size_t i = 1; i < threads_.size(); i++)
        threads_[i]->runTask(task);

    // Run task in the calling (main) thread
    if (includeSelf)
        task(*main());

    // Wait for all other threads to finish
    waitForIdle();
}

void SearchEngine::waitForIdle()
{
#ifdef MULTI_THREADING
    // Iterate all other threads and wait for them to finish
    for (auto &th : threads_)
        if (th->thread.get_id() != std::this_thread::get_id())
            th->waitForIdle();
#endif
}

void SearchEngine::setNumThreads(size_t numThreads)
{
    // Destroy all threads first (which will also wait for them to be idle)
    while (!threads_.empty())
        threads_.pop_back();  // std::unique_ptr will automatically destroy thread

    // Create requested amount of threads
    if (numThreads > 0) {
        bool bindGroup = numThreads > Numa::BindGroupThreshold;

        // The first thread created is the main search thread (id == 0)
        threads_.push_back(std::make_unique<SearchThread>(*this, 0u));

#ifdef MULTI_THREADING
        while (threads_.size() < numThreads) {
            threads_.push_back(std::make_unique<SearchThread>(*this, (uint32_t)threads_.size()));
        }
#endif

        // Init the threads
        for (auto &th : threads_)
            th->init(bindGroup);
    }
}

void SearchEngine::setupSearcher(std::unique_ptr<Searcher> newSearcher)
{
    waitForIdle();

    size_t memLimitKB = 0;
    if (searcher())
        memLimitKB = searcher()->getMemoryLimit();

    assert(newSearcher);
    searcherPtr = std::move(newSearcher);

    if (memLimitKB)
        searcher()->setMemoryLimit(memLimitKB);

    // Re-instantiate all threads
    setNumThreads(threads_.size());
}

void SearchEngine::setupDatabase(std::unique_ptr<Database::DBStorage> dbStorage)
{
    if (!threads_.empty()) {
        waitForIdle();
        for (const auto &th : threads_)
            th->dbClient.reset();
    }

    dbStoragePtr = std::move(dbStorage);
}

void SearchEngine::setupEvaluator(EvaluatorMaker maker)
{
    if (!threads_.empty()) {
        waitForIdle();
        for (const auto &th : threads_) {
            th->board.reset();
            th->evaluator.reset();
        }
    }

    evaluatorMaker = maker;
    ++evaluatorVersion;
}

Board &SearchEngine::prepareTraceBoard(const Board &position, const SearchOptions &options)
{
    waitForIdle();
    completedRootSearch = false;
    completedScoredTurn = false;
    ctx.options         = options;
    main()->setBoardAndEvaluator(position, false);
    return *main()->board;
}

void SearchEngine::startThinking(const Board          &board,
                                 const SearchOptions  &options,
                                 bool                  inPonder,
                                 std::function<void()> onStop)
{
    assert(size() > 0);
    assert(searcher());

    // If we are already thinking, wait for it first
    waitForIdle();
    stopReason.store(StopReason::Running, std::memory_order_relaxed);

    // Compare the previous result and board before replacing either. Consume both
    // checkpoints even if setup fails or the new root needs no search.
    const bool allowContinuation = completedRootSearch;
    const bool continuedTurn     = completedScoredTurn && main()->board
                                   && isOrdinaryTurn(*this, options, inPonder)
                                   && followsPreviousMove(ctx, *main()->board, board, options);
    completedRootSearch = false;
    completedScoredTurn = false;
    ctx.reset(options, inPonder, continuedTurn);
    main()->clear();

    // Clone the input board to main thread and update evaluator
    main()->setBoardAndEvaluator(board, allowContinuation);

    // Expand board candidate if needed
    Opening::expandCandidate(*main()->board);

    // Generate root moves for the main search thread
    generateRootMoves(*main());

    // Launch a small task to clear threads state and copy state from main thread
    runOnAllThreads(
        [mainTh = main(), allowContinuation](SearchThread &th) {
            th.clear();
            th.setBoardAndEvaluator(*mainTh->board, allowContinuation);
            th.rootMoves     = mainTh->rootMoves;
            th.balance2Moves = mainTh->balance2Moves;
        },
        false);

    // Start the main search thread
    main()->runTask([this, onStop = std::move(onStop)](SearchThread &th) {
#ifdef POLICY_TRAINING
        if (!policyTraceSessionPtr)
            runSearch(th);
        else {
            try {
                runSearch(th);
            }
            catch (...) {
                policyTraceSessionPtr->captureFailure(std::current_exception());
                stopThinking();
            }
        }
#else
        runSearch(th);
#endif
        if (onStop)  // If onStop is set, queue a tail task to call it
            main()->runTask([onStop = std::move(onStop)](SearchThread &th) { onStop(); });
    });
}

bool SearchEngine::tryTrivialBestmove(SearchThread &main)
{
    SearchOptions &opts = ctx.options;

    // Probe opening database and find if there is a prepared opening
    if (!opts.disableOpeningQuery
        && Opening::probeOpening(*main.board, opts.rule, ctx.resultAction, ctx.bestMove)) {
        ctx.markPonderingAvailable();
        return true;
    }

    // Check for immediate move
    if (main.rootMoves.empty()) {
        // If there is no stones on board, it is possible that the opponent played a pass
        // move at the start of one game. We just choose the center location to play.
        if (main.board->nonPassMoveCount() == 0) {
            ctx.bestMove = main.board->centerPos();
            return true;
        }

        // No forced defense is legal, or the client has excluded every
        // candidate. Prefer a legal unblocked reply anywhere on the board.
        Pos        fallback = Pos::NONE;
        const bool checkForbidden =
            main.options().rule == RENJU && main.board->sideToMove() == BLACK;
        const auto &blocked = main.options().blockMoves;
        FOR_EVERY_EMPTY_POS(main.board, pos)
        {
            if (checkForbidden && main.board->checkForbiddenPoint(pos))
                continue;
            if (!fallback)
                fallback = pos;
            if (std::find(blocked.begin(), blocked.end(), pos) == blocked.end()) {
                fallback = pos;
                break;
            }
        }

        if (fallback) {
            ctx.bestMove = fallback;
            ctx.printer.printBestmoveWithoutSearch(main, fallback, mated_in(0), 0, nullptr);
        }
        return true;
    }
    // If we are winning, return directly. The winning square can be absent
    // from the root move list (e.g. filtered by blockMoves), in which case
    // rootMoves[0] is an arbitrary candidate and the normal search must run.
    else if (main.board->p4Count(main.board->sideToMove(), A_FIVE)
             && main.board->pattern4(main.rootMoves[0].pv[0], main.board->sideToMove())
                    == A_FIVE) {
        main.rootMoves[0].value = mate_in(1);
        ctx.bestMove            = main.rootMoves[0].pv[0];

        if (searcher()->printsTrivialBestmove)
            ctx.printer.printBestmoveWithoutSearch(main,
                                                   main.rootMoves[0].pv[0],
                                                   main.rootMoves[0].value,
                                                   1,
                                                   &main.rootMoves[0].pv);
        return true;
    }

    return false;
}

void SearchEngine::finalizeResult(SearchThread &main, const RootMove &finalMove)
{
    // Do not record bestmove in pondering
    if (ctx.inPonder.load(std::memory_order_relaxed))
        return;

    // Record best move
    ctx.bestMove = finalMove.pv[0];

    // If swap check is needed, make swap decision according to the rule
    if (ctx.options.swapable)
        ctx.resultAction = Opening::decideAction(*main.board, ctx.options.rule, finalMove.value);
    else if (ctx.options.balanceMode == SearchOptions::BalanceMode::BALANCE_TWO)
        ctx.resultAction = ActionType::Move2;
    else
        ctx.resultAction = ActionType::Move;
}

void SearchEngine::runSearch(SearchThread &main)
{
    // Handle trivial cases that need no real search
    if (tryTrivialBestmove(main)) {
        completedRootSearch = !isTerminating();
        return;
    }

    // Init time management of this search
    ctx.timectl.init(ctx.options.turnTime,
                     ctx.options.matchTime,
                     ctx.options.timeLeft,
                     {main.board->ply(), main.board->movesLeft()});

    // Run the algorithm's main search routine and finalize its result
    const RootMove *finalMove = searcher()->searchMain(main);
    if (finalMove)
        finalizeResult(main, *finalMove);

    // A soft stop may interrupt a helper mid-iteration. Rebuild its evaluator
    // while allowing workers with a completed depth to keep ordering history.
    const auto reason = stopReason.load(std::memory_order_relaxed);
    completedRootSearch =
        reason == StopReason::Running || (reason == StopReason::SoftLimit && size() == 1);
    completedScoredTurn = main.searchData && reason != StopReason::Interrupted && finalMove
                          && finalMove->value > -VALUE_INFINITE && finalMove->value < VALUE_INFINITE
                          && ctx.resultAction == ActionType::Move
                          && isOrdinaryTurn(*this, ctx.options, ctx.inPonder);
}

bool SearchEngine::stopAfterIteration()
{
    // A hard or external stop takes precedence, including during final reporting.
    auto running = StopReason::Running;
    return stopReason.compare_exchange_strong(running, StopReason::SoftLimit,
                                              std::memory_order_relaxed);
}

void SearchEngine::clear(bool clearAllMemory)
{
    if (threads_.empty())
        setNumThreads(Config::GeneralCfg.defaultThreadNum);

    // A stop request only sets the terminate flag; threads drain their
    // current search asynchronously. Wait for them to go idle before the
    // searcher mutates state they still read (TT, reduction tables).
    waitForIdle();

    completedScoredTurn = false;
    if (searcher())
        searcher()->clear(*this, clearAllMemory);
}

SearchEngine::SearchEngine()
{
    ctx.engine = this;

    // Set default searcher
    setupSearcher(createSearcher());
}

SearchEngine::~SearchEngine()
{
#ifdef MULTI_THREADING
    // Stop if there are still some threads thinking
    stopThinking();
#endif
    // Explicitly free all threads
    setNumThreads(0);
}

}  // namespace Search

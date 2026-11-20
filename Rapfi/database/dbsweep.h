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

#pragma once

#include "dbclient.h"
#include "dbstorage.h"

#include <functional>

namespace Database {

/// Scan-based branch operations. Instead of walking the game tree by board and
/// probing every empty cell for children, these sweep the storage's (rule, w, h)
/// section once in ascending key order and match each entry against the branch
/// root with a per-color stone-superset test over its 8 symmetry images.
///
/// Semantics relative to the legacy board walk (decision D2): a descendant is
/// any stored key whose stone sets are per-color supersets of a root image,
/// which has strictly more stones, and whose stone counts and side to move are
/// consistent with strict alternation from the root. This no-pass predicate
/// depends on the resulting key, not the history or number of pass moves.
/// Keys failing the predicate are retained.
/// Unlike the walk, the unfiltered sweep does reach descendants whose
/// connecting intermediate positions are absent from the storage (orphans and
/// the subtrees below them, deleted unless a surviving parent shields them).
/// These are the default StrictAlternation semantics. IncludePass instead
/// selects every per-color root superset in the same rule/size section,
/// including the opposite-side root twin, but excluding the root key itself.
/// It describes structural key closure, not legal-history reconstruction.
///
/// Maintenance calls require exclusive ownership of mutations for their full
/// duration. Parallel scans use owning key ranges, not a frozen snapshot; no
/// other thread may change the source storage while an operation is active.
/// Source callbacks finish before parent queries or deletions begin. Filtered
/// deletion remains entirely serial. A filter must not mutate or recursively
/// maintain the same storage. Callback exceptions propagate without rollback
/// of earlier applied deletion batches or layers.

/// Delete stored descendants of the branch root from the storage. Descendants
/// are processed in ascending stone count with deletions of shallower plies
/// applied first, so every liveness probe sees the settled fate of every
/// parent. The branch root itself is never deleted.
///
/// With the default StrictAlternation scope and no filter, a descendant survives
/// when `checkParentLiveness` is set
/// and it still has a stored parent key that is neither deleted nor the branch
/// root itself -- the same transposition guard as the legacy walk's
/// isKeyReferenced. A stored key with identical stone bytes and the opposite
/// side to move also conservatively protects the descendant as a pass parent.
/// Such a key is an external survivor, never a descendant-selection or
/// reachability edge. Disabling parent liveness disables this protection too.
///
/// With StrictAlternation and a filter, the sweep computes the fixpoint of the legacy
/// walk's DelType semantics for stone-removal edges as a ply-ordered DAG dynamic
/// program, with the additional pass-parent protection described above.
/// Reachability follows stored one-stone chains from the root:
///   - The filter is consulted for entries entered from the root or from a
///     NoDeleteRecursive-kept entry; such a "kept gateway" never counts as the
///     surviving parent of its own children (the walk's thisKey exclusion).
///   - A DeleteRecursive verdict deletes the entry unless another stored,
///     not-deleted parent shields it; below a deleted entry the filter is
///     dropped and descendants cascade away unless any stored parent survives.
///     A cascade deletion overrides the filter verdict, matching the sticky
///     deletions of the walk.
///   - A NoDelete verdict keeps the entry and stops descent through it (the
///     umbrella is path-local: transposed descendants may still be reached and
///     deleted through other stored chains).
/// In filtered mode connectivity is required, so unlike the unfiltered sweep
/// orphans are retained, and so are stored keys the board walk can never probe
/// (keys with repeated coordinates or not in canonical form). Parent liveness
/// is inherent to these semantics; `checkParentLiveness` is ignored when a filter
/// is present. A stored pass parent counts as an ordinary external survivor;
/// it cannot establish connectivity or carry the filter to another entry.
/// Without the additional pass-parent protection, the fixpoint selects
/// deletion where the multithreaded walk was visit-order-dependent (a filter
/// check racing a transposition parent's deletion), reaching the deletions of
/// repeated walks. Pass-parent protection can retain additional entries and
/// their descendants.
///
/// With IncludePass and no filter, same-stone candidate twins form one
/// component and do not protect each other; an outside surviving ordinary
/// parent or noncandidate twin protects the component. The root never acts
/// as a protector.
///
/// With IncludePass and a filter, reachability follows canonical stored ordinary
/// and PASS edges from the virtual root, whether or not the root is stored.
/// Orphans, disconnected twin pairs, and records with noncanonical keys or
/// unprobeable fields (invalid coordinates, counts, or side to move) stay untouched.
/// The root also supplies its PASS twin with a filter edge, and never protects
/// any descendant. `checkParentLiveness` is ignored when a filter is present.
/// Settle a candidate twin pair from its outside inputs before propagating any
/// retained gateway's filter across PASS:
///   - An independently incoming deletion can remove both twins when each has
///     either its own admissible deletion or no outside surviving parent.
///     Such a cascade may override NoDelete or NoDeleteRecursive.
///   - Otherwise, a retained NoDeleteRecursive gateway carries the filter once
///     to its twin. A DeleteRecursive twin with no outside surviving parent is
///     deleted, excluding its one gateway parent. That deletion cannot cascade
///     back through PASS into its own gateway. An additional surviving parent
///     blocks this individual deletion.
/// A blocked DeleteRecursive entry propagates nothing. Final per-entry fates
/// supply ordinary children with filters or cascades in the next stone layer.
///
/// Filtered callbacks receive a fresh temporary record containing captured LVDB
/// fields and empty text; mutations are discarded and the reference must not be
/// retained. Strict callbacks follow ascending key order. IncludePass processes
/// components in that order, initially calls outside-filter-reached members
/// BLACK first, then calls newly reached twins from retained gateways. Each entry
/// is called at most once. A WHITE gateway can therefore be called before its
/// newly reached BLACK twin. Cascade-only entries receive no callback unless a
/// retained gateway subsequently carries a filter to them.
/// @return The number of deleted records.
size_t
sweepDeleteChildren(DBStorage                                          &storage,
                    const DBKey                                        &rootKey,
                    const std::function<DBClient::DelType(DBRecord &)> &deleteFilter = nullptr,
                    bool                                                checkParentLiveness = true,
                    BranchScope                                         scope = BranchScope::StrictAlternation);

/// Copy all stored descendants of the branch root from src into dst, in
/// ascending key order (sorted bulk insertion into dst). Records already
/// present in dst are kept as-is, matching the legacy branch copy. There is no
/// liveness filtering: every descendant is copied. The root itself is not
/// copied (the split's path-to-root copy handles it).
/// Source and destination must be different storage instances. The caller
/// must exclude other destination mutations until the copy completes.
/// Parallel source workers copy all borrowed key/payload bytes into bounded
/// owning queues; the caller applies destination writes in ascending key order.
/// @return The number of records written into dst.
size_t sweepCopyBranch(DBStorage   &dbSrc,
                       DBStorage   &dbDst,
                       const DBKey &rootKey,
                       BranchScope  scope = BranchScope::StrictAlternation);

}  // namespace Database

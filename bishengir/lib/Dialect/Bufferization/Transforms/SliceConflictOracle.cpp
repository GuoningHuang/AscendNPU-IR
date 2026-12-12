//===- SliceConflictOracle.cpp - Conservative slice RaW verifier --------===//
#include "bishengir/Dialect/Bufferization/Transforms/SliceConflictOracle.h"

#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Analysis/Presburger/PresburgerSpace.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

using namespace mlir;
using namespace mlir::presburger;

namespace bishengir::bufferization {
namespace {

// A linear expression in the enclosing loop IVs. Unknown index values are
// deliberately rejected: treating separate dynamic values as independent
// symbols would be unsound if the values change between iterations.
struct Linear {
  int64_t constant = 0;
  SmallVector<int64_t> coeff;
};
struct Slice {
  Value root;
  SmallVector<Linear> offset;
  SmallVector<int64_t> size, stride;
  bool exactSizes = true;
};

static bool addChecked(int64_t a, int64_t b, int64_t &out) {
  return !llvm::AddOverflow(a, b, out);
}
static bool mulChecked(int64_t a, int64_t b, int64_t &out) {
  return !llvm::MulOverflow(a, b, out);
}
static std::optional<Linear> add(Linear lhs, const Linear &rhs) {
  if (!addChecked(lhs.constant, rhs.constant, lhs.constant))
    return std::nullopt;
  for (unsigned i = 0; i < lhs.coeff.size(); ++i)
    if (!addChecked(lhs.coeff[i], rhs.coeff[i], lhs.coeff[i]))
      return std::nullopt;
  return lhs;
}
static std::optional<Linear> scale(Linear lhs, int64_t factor) {
  if (!mulChecked(lhs.constant, factor, lhs.constant))
    return std::nullopt;
  for (int64_t &c : lhs.coeff)
    if (!mulChecked(c, factor, c))
      return std::nullopt;
  return lhs;
}
static std::optional<int64_t> constant(Value v) {
  APInt n;
  if (matchPattern(v, m_ConstantInt(&n)) && n.isSignedIntN(64))
    return n.getSExtValue();
  return std::nullopt;
}
static std::optional<int64_t> constant(OpFoldResult ofr) {
  if (auto attr = dyn_cast<Attribute>(ofr)) {
    if (auto i = dyn_cast<IntegerAttr>(attr))
      return i.getInt();
    return std::nullopt;
  }
  return constant(cast<Value>(ofr));
}

static std::optional<Linear> parseValue(Value v, ArrayRef<scf::ForOp> loops,
                                        unsigned depth);
static std::optional<Linear> parseAffine(AffineExpr e, ValueRange operands,
                                         unsigned dims,
                                         ArrayRef<scf::ForOp> loops,
                                         unsigned depth) {
  if (depth > 24)
    return std::nullopt;
  Linear zero{0, SmallVector<int64_t>(loops.size(), 0)};
  if (auto c = dyn_cast<AffineConstantExpr>(e)) {
    zero.constant = c.getValue();
    return zero;
  }
  if (auto d = dyn_cast<AffineDimExpr>(e))
    return parseValue(operands[d.getPosition()], loops, depth + 1);
  if (auto s = dyn_cast<AffineSymbolExpr>(e))
    return parseValue(operands[dims + s.getPosition()], loops, depth + 1);
  auto b = dyn_cast<AffineBinaryOpExpr>(e);
  if (!b)
    return std::nullopt;
  if (b.getKind() == AffineExprKind::Add) {
    auto lhs = parseAffine(b.getLHS(), operands, dims, loops, depth + 1);
    auto rhs = parseAffine(b.getRHS(), operands, dims, loops, depth + 1);
    return lhs && rhs ? add(*lhs, *rhs) : std::nullopt;
  }
  if (b.getKind() == AffineExprKind::Mul) {
    if (auto c = dyn_cast<AffineConstantExpr>(b.getLHS())) {
      auto rhs = parseAffine(b.getRHS(), operands, dims, loops, depth + 1);
      return rhs ? scale(*rhs, c.getValue()) : std::nullopt;
    }
    if (auto c = dyn_cast<AffineConstantExpr>(b.getRHS())) {
      auto lhs = parseAffine(b.getLHS(), operands, dims, loops, depth + 1);
      return lhs ? scale(*lhs, c.getValue()) : std::nullopt;
    }
  }
  return std::nullopt;
}
static std::optional<Linear> parseValue(Value v, ArrayRef<scf::ForOp> loops,
                                        unsigned depth) {
  if (depth > 24)
    return std::nullopt;
  Linear result{0, SmallVector<int64_t>(loops.size(), 0)};
  if (auto c = constant(v)) {
    result.constant = *c;
    return result;
  }
  for (unsigned i = 0; i < loops.size(); ++i)
    if (v == scf::ForOp(loops[i]).getInductionVar()) {
      result.coeff[i] = 1;
      return result;
    }
  if (auto op = v.getDefiningOp<arith::AddIOp>()) {
    auto a = parseValue(op.getLhs(), loops, depth + 1);
    auto b = parseValue(op.getRhs(), loops, depth + 1);
    return a && b ? add(*a, *b) : std::nullopt;
  }
  if (auto op = v.getDefiningOp<arith::SubIOp>()) {
    auto a = parseValue(op.getLhs(), loops, depth + 1);
    auto b = parseValue(op.getRhs(), loops, depth + 1);
    auto neg = b ? scale(*b, -1) : std::nullopt;
    return a && neg ? add(*a, *neg) : std::nullopt;
  }
  if (auto op = v.getDefiningOp<arith::MulIOp>()) {
    if (auto c = constant(op.getLhs())) {
      auto rhs = parseValue(op.getRhs(), loops, depth + 1);
      return rhs ? scale(*rhs, *c) : std::nullopt;
    }
    if (auto c = constant(op.getRhs())) {
      auto lhs = parseValue(op.getLhs(), loops, depth + 1);
      return lhs ? scale(*lhs, *c) : std::nullopt;
    }
  }
  if (auto op = v.getDefiningOp<affine::AffineApplyOp>())
    if (op.getAffineMap().getNumResults() == 1)
      return parseAffine(op.getAffineMap().getResult(0), op.getMapOperands(),
                         op.getAffineMap().getNumDims(), loops, depth + 1);
  return std::nullopt;
}
static std::optional<Linear> parse(OpFoldResult v, ArrayRef<scf::ForOp> loops) {
  if (auto c = constant(v))
    return Linear{*c, SmallVector<int64_t>(loops.size(), 0)};
  if (auto value = dyn_cast<Value>(v))
    return parseValue(value, loops, 0);
  return std::nullopt;
}

// A constant arm of affine.min is a proven upper bound even when the other
// arms depend on a loop IV or a dynamic tile boundary.
static std::optional<int64_t> sizeUpperBound(OpFoldResult size) {
  if (auto n = constant(size))
    return n;
  auto value = dyn_cast<Value>(size);
  if (!value)
    return std::nullopt;
  if (auto minOp = value.getDefiningOp<affine::AffineMinOp>()) {
    std::optional<int64_t> bound;
    for (AffineExpr expr : minOp.getAffineMap().getResults())
      if (auto c = dyn_cast<AffineConstantExpr>(expr))
        bound = bound ? std::min(*bound, c.getValue()) : c.getValue();
    return bound;
  }
  return std::nullopt;
}

static SmallVector<scf::ForOp> enclosingLoops(Operation *op) {
  SmallVector<scf::ForOp> loops;
  for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
    if (auto loop = dyn_cast<scf::ForOp>(p))
      loops.push_back(loop);
  std::reverse(loops.begin(), loops.end());
  return loops;
}
// A block can execute again through an unstructured CFG backedge.
static bool isInCFGCycle(Block *block) {
  if (block->getParent()->hasOneBlock())
    return false;
  SmallVector<Block *> queue(block->getSuccessors());
  llvm::SmallPtrSet<Block *, 16> seen;
  for (size_t i = 0; i < queue.size(); ++i) {
    Block *next = queue[i];
    if (next == block)
      return true;
    if (seen.insert(next).second)
      for (Block *successor : next->getSuccessors())
        queue.push_back(successor);
  }
  return false;
}

static bool canReachViaCFG(Operation *from, Operation *to) {
  for (Region *region = from->getParentRegion(); region;
       region = region->getParentOp()->getParentRegion()) {
    if (region->hasOneBlock())
      continue;
    Operation *fromAnchor = from, *toAnchor = to;
    while (fromAnchor && fromAnchor->getParentRegion() != region)
      fromAnchor = fromAnchor->getParentOp();
    while (toAnchor && toAnchor->getParentRegion() != region)
      toAnchor = toAnchor->getParentOp();
    if (!fromAnchor || !toAnchor)
      continue;
    Block *target = toAnchor->getBlock();
    SmallVector<Block *> queue(fromAnchor->getBlock()->getSuccessors());
    llvm::SmallPtrSet<Block *, 16> seen;
    for (size_t i = 0; i < queue.size(); ++i) {
      Block *next = queue[i];
      if (next == target)
        return true;
      if (seen.insert(next).second)
        for (Block *successor : next->getSuccessors())
          queue.push_back(successor);
    }
    return false;
  }
  return false;
}

// A repetitive region with an unknown iteration domain invalidates temporal
// reasoning even when a known scf.for is also present.
static bool hasUnsupportedRepeat(Operation *op) {
  for (Operation *p = op; p; p = p->getParentOp()) {
    if (isa<scf::WhileOp, scf::ParallelOp, affine::AffineForOp>(p) ||
        (p->getBlock() && isInCFGCycle(p->getBlock())))
      return true;
    if (isa<func::FuncOp>(p))
      break;
  }
  return false;
}
static bool before(Operation *a, Operation *b, DominanceInfo &dom) {
  for (Operation *p = a; p; p = p->getParentOp()) {
    if (p->isProperAncestor(b))
      return false;
    if (dom.properlyDominates(p, b))
      return true;
  }
  return false;
}

static bool applySlice(Slice &s, ArrayRef<OpFoldResult> offsets,
                       ArrayRef<OpFoldResult> sizes,
                       ArrayRef<OpFoldResult> strides,
                       ArrayRef<scf::ForOp> loops) {
  if (offsets.size() != s.offset.size() || sizes.size() != s.offset.size() ||
      strides.size() != s.offset.size())
    return false;
  for (unsigned d = 0; d < offsets.size(); ++d) {
    auto off = parse(offsets[d], loops);
    auto size = sizeUpperBound(sizes[d]);
    s.exactSizes &= constant(sizes[d]).has_value();
    auto stride = constant(strides[d]);
    if (!off || !size || !stride || *size < 0 || *stride <= 0)
      return false;
    auto translated = scale(*off, s.stride[d]);
    if (!translated)
      return false;
    auto newOffset = add(s.offset[d], *translated);
    int64_t newStride;
    if (!newOffset || !mulChecked(s.stride[d], *stride, newStride))
      return false;
    s.offset[d] = *newOffset;
    s.size[d] = *size;
    s.stride[d] = newStride;
  }
  return true;
}

// A scalar tensor access touches one element in every tensor dimension.
static bool applyPoint(Slice &s, ValueRange indices,
                       ArrayRef<scf::ForOp> loops) {
  if (indices.size() != s.offset.size())
    return false;
  for (unsigned d = 0; d < indices.size(); ++d) {
    auto index = parseValue(indices[d], loops, 0);
    if (!index)
      return false;
    auto translated = scale(*index, s.stride[d]);
    auto newOffset = translated ? add(s.offset[d], *translated) : std::nullopt;
    if (!newOffset)
      return false;
    s.offset[d] = *newOffset;
    s.size[d] = 1;
  }
  return true;
}

// A slice is represented in its root tensor's coordinate system. Rank
// reduction, reshaping and unsupported forwarding yield an unknown result.
static std::optional<Slice> compose(OpOperand *use, ArrayRef<scf::ForOp> loops,
                                    Value expectedRoot, bool isWrite) {
  if (!use)
    return std::nullopt;
  Value value = use->get();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type)
    return std::nullopt;
  Slice s;
  for (int64_t dimension : type.getShape()) {
    s.offset.push_back(Linear{0, SmallVector<int64_t>(loops.size(), 0)});
    s.size.push_back(dimension);
    s.stride.push_back(1);
  }
  Operation *owner = use->getOwner();
  if (auto extract = dyn_cast<tensor::ExtractSliceOp>(owner)) {
    if (value == extract.getSource() && !isWrite &&
        !applySlice(s, extract.getMixedOffsets(), extract.getMixedSizes(),
                    extract.getMixedStrides(), loops))
      return std::nullopt;
  } else if (auto insert = dyn_cast<tensor::InsertSliceOp>(owner)) {
    if (value == insert.getDest() && isWrite &&
        !applySlice(s, insert.getMixedOffsets(), insert.getMixedSizes(),
                    insert.getMixedStrides(), loops))
      return std::nullopt;
  } else if (auto extract = dyn_cast<tensor::ExtractOp>(owner)) {
    if (value == extract.getTensor() && !isWrite &&
        !applyPoint(s, extract.getIndices(), loops))
      return std::nullopt;
  } else if (auto insert = dyn_cast<tensor::InsertOp>(owner)) {
    if (value == insert.getDest() && isWrite &&
        !applyPoint(s, insert.getIndices(), loops))
      return std::nullopt;
  } else if (!isa<func::CallOp, scf::YieldOp>(owner)) {
    // Other reads/writes (e.g. vector transfer) require a separate access
    // footprint; their whole operand is a conservative superset only when
    // establishing disjointness, never when establishing a conflict.
  }

  SmallPtrSet<void *, 16> seen;
  for (unsigned n = 0; n < 32; ++n) {
    if (!seen.insert(value.getAsOpaquePointer()).second)
      return std::nullopt;
    if (auto blockArg = dyn_cast<BlockArgument>(value)) {
      if (auto loop =
              dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp())) {
        if (blockArg.getArgNumber() == 0)
          return std::nullopt;
        unsigned i = blockArg.getArgNumber() - 1;
        if (i >= loop.getInitArgs().size())
          return std::nullopt;
        value = loop.getInitArgs()[i];
        continue;
      }
      s.root = value;
      break;
    }
    Operation *def = value.getDefiningOp();
    if (auto loop = dyn_cast<scf::ForOp>(def)) {
      // A for-result is the yielded value from the final iteration. Follow
      // that value through its destination chain to the iter_arg/init view.
      auto result = dyn_cast<OpResult>(value);
      auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
      if (!result || !yield ||
          result.getResultNumber() >= yield.getNumOperands())
        return std::nullopt;
      value = yield.getOperand(result.getResultNumber());
      continue;
    }
    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(def)) {
      auto resultType = dyn_cast<RankedTensorType>(slice.getResult().getType());
      auto srcType = dyn_cast<RankedTensorType>(slice.getSource().getType());
      if (!resultType || !srcType ||
          s.offset.size() != static_cast<unsigned>(resultType.getRank()) ||
          slice.getMixedOffsets().size() !=
              static_cast<unsigned>(srcType.getRank()))
        return std::nullopt;
      // Reintroduce unit dimensions dropped by a rank-reducing slice.
      if (resultType.getRank() != srcType.getRank()) {
        auto dropped = slice.getDroppedDims();
        SmallVector<Linear> expandedOffsets;
        SmallVector<int64_t> expandedSizes, expandedStrides;
        unsigned next = 0;
        for (unsigned dim = 0; dim < static_cast<unsigned>(srcType.getRank());
             ++dim) {
          if (dropped.test(dim)) {
            expandedOffsets.push_back(
                Linear{0, SmallVector<int64_t>(loops.size(), 0)});
            expandedSizes.push_back(1);
            expandedStrides.push_back(1);
          } else {
            if (next >= s.offset.size())
              return std::nullopt;
            expandedOffsets.push_back(s.offset[next]);
            expandedSizes.push_back(s.size[next]);
            expandedStrides.push_back(s.stride[next++]);
          }
        }
        if (next != s.offset.size())
          return std::nullopt;
        s.offset = std::move(expandedOffsets);
        s.size = std::move(expandedSizes);
        s.stride = std::move(expandedStrides);
      }
      // Change coordinates from the slice result into the source tensor.
      for (unsigned d = 0; d < s.offset.size(); ++d) {
        auto off = parse(slice.getMixedOffsets()[d], loops);
        auto stride = constant(slice.getMixedStrides()[d]);
        int64_t newStride;
        if (!off || !stride || *stride <= 0 ||
            !mulChecked(s.stride[d], *stride, newStride))
          return std::nullopt;
        auto shifted = scale(s.offset[d], *stride);
        if (!shifted)
          return std::nullopt;
        auto newOffset = add(*off, *shifted);
        if (!newOffset)
          return std::nullopt;
        s.offset[d] = *newOffset;
        s.stride[d] = newStride;
      }
      value = slice.getSource();
      continue;
    }
    if (auto insert = dyn_cast<tensor::InsertSliceOp>(def)) {
      value = insert.getDest();
      continue;
    }
    if (auto insert = dyn_cast<tensor::InsertOp>(def)) {
      value = insert.getDest();
      continue;
    }
    if (auto transfer = dyn_cast<vector::TransferWriteOp>(def)) {
      // Tensor transfer_write returns the same coordinate system as its
      // destination operand. Its element writes are accounted for separately.
      if (transfer->getNumResults() != 1 ||
          !isa<RankedTensorType>(transfer.getSource().getType()))
        return std::nullopt;
      value = transfer.getSource();
      continue;
    }
    // Shape casts are only safe when the coordinate system is identical.
    if (auto expand = dyn_cast<tensor::ExpandShapeOp>(def)) {
      if (expand.getSrc().getType() != expand.getResult().getType())
        return std::nullopt;
      value = expand.getSrc();
      continue;
    }
    if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(def)) {
      if (collapse.getSrc().getType() != collapse.getResult().getType())
        return std::nullopt;
      value = collapse.getSrc();
      continue;
    }
    // Unknown tensor-producing operations may forward a different buffer
    // with an unmodeled coordinate transformation.
    if ((!expectedRoot || value != expectedRoot) &&
        !isa<tensor::EmptyOp, arith::ConstantOp,
             mlir::bufferization::AllocTensorOp>(def))
      return std::nullopt;
    s.root = value;
    break;
  }
  if (!s.root || (expectedRoot && s.root != expectedRoot))
    return std::nullopt;
  return s;
}

static bool staticDisjoint(const Slice &a, const Slice &b) {
  if (a.offset.size() != b.offset.size())
    return false;
  for (unsigned k = 0; k < a.size.size(); ++k) {
    if (a.size[k] == 0 || b.size[k] == 0)
      return true;
    if (llvm::any_of(a.offset[k].coeff, [](int64_t c) { return c != 0; }) ||
        llvm::any_of(b.offset[k].coeff, [](int64_t c) { return c != 0; }))
      continue;
    int64_t ra, rb, maxA, maxB;
    if (!mulChecked(a.size[k] - 1, a.stride[k], ra) ||
        !mulChecked(b.size[k] - 1, b.stride[k], rb) ||
        !addChecked(a.offset[k].constant, ra, maxA) ||
        !addChecked(b.offset[k].constant, rb, maxB))
      continue;
    if (maxA < b.offset[k].constant || maxB < a.offset[k].constant)
      return true;
  }
  return false;
}
static bool sameAccess(const Slice &a, const Slice &b) {
  if (a.size != b.size || a.stride != b.stride ||
      a.offset.size() != b.offset.size())
    return false;
  for (unsigned d = 0; d < a.offset.size(); ++d)
    if (a.offset[d].constant != b.offset[d].constant ||
        a.offset[d].coeff != b.offset[d].coeff)
      return false;
  return true;
}
static bool independentIterations(const Slice &s, ArrayRef<scf::ForOp> loops) {
  for (unsigned k = 0; k < loops.size(); ++k) {
    bool covered = false;
    auto step = constant(scf::ForOp(loops[k]).getStep());
    if (!step || *step <= 0)
      return false;
    for (unsigned d = 0; d < s.size.size(); ++d) {
      int64_t delta;
      if (!s.offset[d].coeff[k])
        continue;
      bool dedicated = true;
      for (unsigned other = 0; other < loops.size(); ++other)
        if (other != k && s.offset[d].coeff[other])
          dedicated = false;
      if (!dedicated || s.stride[d] != 1 ||
          !mulChecked(s.offset[d].coeff[k], *step, delta) ||
          delta == std::numeric_limits<int64_t>::min())
        continue;
      if (static_cast<uint64_t>(delta < 0 ? -delta : delta) >=
          static_cast<uint64_t>(s.size[d]))
        covered = true;
    }
    if (!covered)
      return false;
  }
  return !loops.empty();
}

// A read in a nested loop may precede a write in an outer loop. Both accesses
// can still be disjoint across outer iterations when each common IV controls
// one dedicated dimension of their identical slice coordinates.
static bool outerIterationsDisjoint(const Slice &read, const Slice &write,
                                    ArrayRef<scf::ForOp> loops,
                                    unsigned commonDepth) {
  if (read.size.size() != write.size.size())
    return false;
  for (unsigned k = 0; k < commonDepth; ++k) {
    auto step = constant(scf::ForOp(loops[k]).getStep());
    if (!step || *step <= 0)
      return false;
    bool covered = false;
    for (unsigned dim = 0; dim < read.size.size(); ++dim) {
      if (read.stride[dim] != 1 || write.stride[dim] != 1 ||
          read.offset[dim].constant != write.offset[dim].constant ||
          read.offset[dim].coeff != write.offset[dim].coeff ||
          !read.offset[dim].coeff[k])
        continue;
      bool dedicated = true;
      for (unsigned other = 0; other < loops.size(); ++other)
        if (other != k && read.offset[dim].coeff[other])
          dedicated = false;
      int64_t delta;
      if (!dedicated || !mulChecked(read.offset[dim].coeff[k], *step, delta) ||
          delta == std::numeric_limits<int64_t>::min())
        continue;
      uint64_t distance = static_cast<uint64_t>(delta < 0 ? -delta : delta);
      if (distance >= static_cast<uint64_t>(read.size[dim]) &&
          distance >= static_cast<uint64_t>(write.size[dim]))
        covered = true;
    }
    if (!covered)
      return false;
  }
  return true;
}

// Dynamic bounds must be invariant over all modeled iterations. A bound
// defined inside a loop cannot be represented by a single shared symbol.
static bool invariantBound(Value bound, ArrayRef<scf::ForOp> loops) {
  if (constant(bound))
    return true;
  Operation *def = bound.getDefiningOp();
  if (!def)
    if (auto arg = dyn_cast<BlockArgument>(bound))
      def = arg.getOwner()->getParentOp();
  if (!def)
    return false;
  for (scf::ForOp loop : loops)
    if (loop.getOperation() == def || loop->isAncestor(def))
      return false;
  return true;
}

// Relation variable order: read IVs, write IVs, element coordinates,
// invariant bound symbols (lower, upper for each loop), then existential
// loop quotients and per-access slice indices.
static bool feasible(const Slice &read, const Slice &write,
                     ArrayRef<scf::ForOp> loops, int earlierDepth,
                     bool sameIteration) {
  const unsigned d = loops.size(), rank = read.size.size();
  const unsigned symbols = 2 * d;
  const unsigned vars = 2 * d + rank + symbols + 2 * d + 2 * rank;
  IntegerPolyhedron rel(
      PresburgerSpace::getSetSpace(2 * d + rank, symbols, 2 * d + 2 * rank));
  auto row = [&] { return SmallVector<int64_t>(vars + 1, 0); };
  for (unsigned k = 0; k < d; ++k) {
    auto lb = constant(scf::ForOp(loops[k]).getLowerBound());
    auto ub = constant(scf::ForOp(loops[k]).getUpperBound());
    auto step = constant(scf::ForOp(loops[k]).getStep());
    if (!step || *step <= 0)
      return true; // Caller must have validated before invoking.
    for (unsigned side = 0; side < 2; ++side) {
      unsigned iv = side * d + k;
      auto lower = row();
      lower[iv] = 1;
      if (lb)
        lower.back() = -*lb;
      else
        lower[2 * d + rank + 2 * k] = -1;
      auto upper = row();
      upper[iv] = -1;
      if (ub)
        upper.back() = *ub - 1;
      else {
        upper[2 * d + rank + 2 * k + 1] = 1;
        upper.back() = -1;
      }
      auto congruence = row();
      congruence[iv] = 1;
      congruence[2 * d + rank + symbols + side * d + k] = -*step;
      if (lb)
        congruence.back() = -*lb;
      else
        congruence[2 * d + rank + 2 * k] = -1;
      rel.addInequality(lower);
      rel.addInequality(upper);
      rel.addEquality(congruence);
    }
  }
  for (unsigned dim = 0; dim < rank; ++dim) {
    for (unsigned side = 0; side < 2; ++side) {
      const Slice &s = side ? write : read;
      unsigned t = 2 * d + rank + symbols + 2 * d + side * rank + dim;
      auto at = row();
      at[2 * d + dim] = 1;
      at[t] = -s.stride[dim];
      for (unsigned k = 0; k < d; ++k)
        at[side * d + k] = -s.offset[dim].coeff[k];
      at.back() = -s.offset[dim].constant;
      rel.addEquality(at);
      auto lo = row();
      lo[t] = 1;
      rel.addInequality(lo);
      auto hi = row();
      hi[t] = -1;
      hi.back() = s.size[dim] - 1;
      rel.addInequality(hi);
    }
  }
  for (unsigned k = 0; k < d; ++k) {
    if (!sameIteration && static_cast<int>(k) > earlierDepth)
      break;
    auto order = row();
    order[k] = 1;
    order[d + k] = -1;
    if (sameIteration || static_cast<int>(k) < earlierDepth)
      rel.addEquality(order);
    else {
      order.back() = -1;
      rel.addInequality(order);
    }
  }
  return !rel.isEmptyByGCDTest() && !rel.isEmpty();
}

} // namespace

SliceConflictOracle::SliceConflictOracle(SliceConflictOracleOptions opts)
    : options(opts) {}

bool SliceConflictOracle::areMutuallyExclusive(Operation *a,
                                               Operation *b) const {
  if (!a || !b)
    return false;
  for (Operation *pa = a; pa; pa = pa->getParentOp()) {
    auto ifOp = dyn_cast<scf::IfOp>(pa);
    if (!ifOp)
      continue;
    // The two branches can execute in distinct iterations with different
    // predicates; exclusion of one execution does not prove RaW exclusion.
    bool repeated = false;
    for (Operation *p = ifOp; p; p = p->getParentOp()) {
      repeated |=
          isa<scf::ForOp, scf::WhileOp, scf::ParallelOp, affine::AffineForOp>(
              p) ||
          (p->getBlock() && isInCFGCycle(p->getBlock()));
      if (isa<func::FuncOp>(p))
        break;
    }
    if (repeated)
      continue;
    auto branch = [&](Operation *child) -> int {
      for (Operation *p = child; p && p != ifOp; p = p->getParentOp()) {
        if (p->getParentRegion() == &ifOp.getThenRegion())
          return 1;
        if (p->getParentRegion() == &ifOp.getElseRegion())
          return 2;
      }
      return 0;
    };
    int left = branch(a), right = branch(b);
    if (left && right && left != right)
      return true;
  }
  return false;
}

ConflictResult
SliceConflictOracle::checkSliceRaWConflict(OpOperand *uRead, OpOperand *uWrite,
                                           DominanceInfo &domInfo,
                                           Value sharedRoot) {
  auto fallback = [&]() {
    ++stats.fallbacks;
    return ConflictResult::UnknownFallback;
  };
  if (!uRead || !uWrite)
    return fallback();
  // The destination operand of insert_slice or scalar insert reads the
  // untouched complement of its own write. No same-iteration RaW exists;
  // prove that different iterations write disjoint slices or points.
  if (uRead == uWrite && uWrite->getOperandNumber() == 1 &&
      isa<tensor::InsertSliceOp, tensor::InsertOp>(uWrite->getOwner())) {
    auto loops = enclosingLoops(uWrite->getOwner());
    if (!hasUnsupportedRepeat(uWrite->getOwner())) {
      auto written = compose(uWrite, loops, sharedRoot, /*isWrite=*/true);
      if (written &&
          llvm::all_of(written->size, [](int64_t n) { return n >= 0; }) &&
          (loops.empty() || independentIterations(*written, loops))) {
        ++stats.tier1Resolved;
        return ConflictResult::NoConflict;
      }
    }
    return fallback();
  }
  auto key = std::make_pair(uRead, uWrite);
  if (!sharedRoot) {
    auto found = memoCache.find(key);
    if (found != memoCache.end()) {
      ++stats.cacheHits;
      return found->second;
    }
  }
  auto result = [&]() -> ConflictResult {
    Operation *readOp = uRead->getOwner(), *writeOp = uWrite->getOwner();
    if (areMutuallyExclusive(readOp, writeOp)) {
      ++stats.tier0Resolved;
      return ConflictResult::NoConflict;
    }
    auto readsLoops = enclosingLoops(readOp);
    auto writesLoops = enclosingLoops(writeOp);
    if (hasUnsupportedRepeat(readOp) || hasUnsupportedRepeat(writeOp))
      return fallback();
    if (readsLoops.empty() && writesLoops.empty() &&
        before(readOp, writeOp, domInfo) && !canReachViaCFG(writeOp, readOp)) {
      ++stats.tier0Resolved;
      return ConflictResult::NoConflict;
    }
    if (readsLoops != writesLoops) {
      unsigned common = std::min(readsLoops.size(), writesLoops.size());
      if (!std::equal(readsLoops.begin(), readsLoops.begin() + common,
                      writesLoops.begin()))
        return fallback();
      // A source operand that directly consumes a nested loop result reads
      // the value produced by that loop. An inner write feeding the result is
      // an intended producer dependency, while earlier outer iterations must
      // still be shown disjoint from this read.
      bool consumesWrittenLoopResult = false;
      if (auto insert = dyn_cast<tensor::InsertSliceOp>(readOp))
        if (uRead->getOperandNumber() == 0)
          if (auto producer = uRead->get().getDefiningOp<scf::ForOp>())
            consumesWrittenLoopResult = producer->isProperAncestor(writeOp) &&
                                        before(writeOp, readOp, domInfo);
      if (!before(readOp, writeOp, domInfo) && !consumesWrittenLoopResult)
        return fallback();
      ArrayRef<scf::ForOp> allLoops = readsLoops.size() >= writesLoops.size()
                                          ? ArrayRef<scf::ForOp>(readsLoops)
                                          : ArrayRef<scf::ForOp>(writesLoops);
      auto nestedRead = compose(uRead, allLoops, sharedRoot,
                                /*isWrite=*/false);
      auto outerWrite = compose(uWrite, allLoops, sharedRoot,
                                /*isWrite=*/true);
      if (!nestedRead || !outerWrite || nestedRead->root != outerWrite->root ||
          llvm::any_of(nestedRead->size, [](int64_t n) { return n < 0; }) ||
          llvm::any_of(outerWrite->size, [](int64_t n) { return n < 0; }) ||
          !outerIterationsDisjoint(*nestedRead, *outerWrite, allLoops, common))
        return fallback();
      ++stats.tier1Resolved;
      return ConflictResult::NoConflict;
    }
    auto read = compose(uRead, readsLoops, sharedRoot, /*isWrite=*/false);
    auto write = compose(uWrite, readsLoops, sharedRoot, /*isWrite=*/true);
    if (!read || !write || read->root != write->root ||
        read->size.size() != write->size.size() ||
        llvm::any_of(read->size, [](int64_t n) { return n < 0; }) ||
        llvm::any_of(write->size, [](int64_t n) { return n < 0; }))
      return fallback();
    if (staticDisjoint(*read, *write)) {
      ++stats.tier0Resolved;
      return ConflictResult::NoConflict;
    }
    bool sameInsertSourceDest =
        readOp == writeOp && isa<tensor::InsertSliceOp>(readOp) &&
        uRead->getOperandNumber() == 0 && uWrite->getOperandNumber() == 1;
    if (sameAccess(*read, *write) &&
        (before(readOp, writeOp, domInfo) || sameInsertSourceDest) &&
        (readsLoops.empty() || independentIterations(*read, readsLoops))) {
      ++stats.tier1Resolved;
      return ConflictResult::NoConflict;
    }
    if (!options.enablePresburger ||
        2 * readsLoops.size() + read->size.size() > options.maxPresburgerDims)
      return fallback();
    for (scf::ForOp loop : readsLoops) {
      auto lb = constant(loop.getLowerBound());
      auto ub = constant(loop.getUpperBound());
      auto step = constant(loop.getStep());
      if (!step || *step <= 0 ||
          (lb && *lb == std::numeric_limits<int64_t>::min()) ||
          (ub && *ub == std::numeric_limits<int64_t>::min()) ||
          (!lb && !invariantBound(loop.getLowerBound(), readsLoops)) ||
          (!ub && !invariantBound(loop.getUpperBound(), readsLoops)))
        return fallback();
    }
    for (unsigned k = 0; k < readsLoops.size(); ++k)
      if (feasible(*read, *write, readsLoops, k, false)) {
        if (!read->exactSizes || !write->exactSizes)
          return fallback();
        ++stats.tier2PresburgerResolved;
        return ConflictResult::Conflict;
      }
    // For unequal scalar point indices, also reject overlap with a write in
    // a later iteration. The loop-carried tensor can be reused through its
    // yielded value, so this potential dependence remains conservative.
    if (isa<tensor::ExtractOp>(readOp) && isa<tensor::InsertOp>(writeOp) &&
        !sameAccess(*read, *write))
      for (unsigned k = 0; k < readsLoops.size(); ++k)
        if (feasible(*write, *read, readsLoops, k, false)) {
          ++stats.tier2PresburgerResolved;
          return ConflictResult::Conflict;
        }
    if (!before(readOp, writeOp, domInfo) &&
        feasible(*read, *write, readsLoops, -1, true)) {
      if (!read->exactSizes || !write->exactSizes)
        return fallback();
      ++stats.tier2PresburgerResolved;
      return ConflictResult::Conflict;
    }
    ++stats.tier2PresburgerResolved;
    return ConflictResult::NoConflict;
  }();
  if (!sharedRoot)
    memoCache[key] = result;
  return result;
}

ConflictResult SliceConflictOracle::checkCalleeArgsRaWConflict(
    func::FuncOp callee, unsigned readArgIdx, unsigned writeArgIdx) {
  if (!callee || callee.isExternal() ||
      readArgIdx >= callee.getNumArguments() ||
      writeArgIdx >= callee.getNumArguments()) {
    ++stats.fallbacks;
    return ConflictResult::UnknownFallback;
  }
  // An aliased read and write of the same formal argument is a conflict.
  if (readArgIdx == writeArgIdx)
    return ConflictResult::Conflict;
  Value readArg = callee.getArgument(readArgIdx);
  Value writeArg = callee.getArgument(writeArgIdx);
  // The solver supplies only exact zero-origin alias pairs. Equal formal
  // tensor types are necessary for their local coordinates to coincide.
  if (readArg.getType() != writeArg.getType()) {
    ++stats.fallbacks;
    return ConflictResult::UnknownFallback;
  }
  DominanceInfo dom(callee);
  struct Uses {
    SmallVector<OpOperand *> reads, writes;
    bool unknown = false;
  };
  auto gather = [&](Value arg) {
    Uses found;
    SmallVector<Value> worklist{arg};
    llvm::DenseSet<Value> visited;
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      if (!visited.insert(value).second)
        continue;
      for (OpOperand &use : value.getUses()) {
        Operation *op = use.getOwner();
        if (auto extract = dyn_cast<tensor::ExtractSliceOp>(op)) {
          if (use.getOperandNumber() != 0) {
            found.unknown = true;
            continue;
          }
          found.reads.push_back(&use);
          worklist.push_back(extract.getResult());
        } else if (auto insert = dyn_cast<tensor::InsertSliceOp>(op)) {
          if (use.getOperandNumber() == 0)
            found.reads.push_back(&use); // Full source tensor is read.
          else if (use.getOperandNumber() == 1) {
            found.reads.push_back(
                &use); // Destination may be read outside slice.
            found.writes.push_back(&use);
            worklist.push_back(insert.getResult());
          } else
            found.unknown = true;
        } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
          if (use.getOperandNumber() < 3) {
            found.unknown = true;
            continue;
          }
          unsigned index = use.getOperandNumber() - 3;
          if (index >= loop.getRegionIterArgs().size()) {
            found.unknown = true;
            continue;
          }
          worklist.push_back(loop.getRegionIterArgs()[index]);
          worklist.push_back(loop.getResults()[index]);
        } else if (auto yield = dyn_cast<scf::YieldOp>(op)) {
          if (auto loop = dyn_cast<scf::ForOp>(yield->getParentOp())) {
            unsigned index = use.getOperandNumber();
            if (index < loop.getRegionIterArgs().size()) {
              worklist.push_back(loop.getRegionIterArgs()[index]);
              worklist.push_back(loop.getResults()[index]);
            } else
              found.unknown = true;
          } else
            found.unknown = true;
        } else if (isa<func::ReturnOp>(op)) {
          // Passing a tensor out of this function does not access its contents.
        } else if (isa<vector::TransferReadOp, tensor::ExtractOp>(op)) {
          found.reads.push_back(&use);
        } else if (auto transfer = dyn_cast<vector::TransferWriteOp>(op)) {
          if (use.getOperandNumber() != 1 ||
              !isa<RankedTensorType>(transfer.getSource().getType()) ||
              transfer->getNumResults() != 1) {
            found.unknown = true;
            continue;
          }
          // Tensor transfer_write produces an immutable SSA value. A result
          // with no uses cannot affect any callee output or later read.
          if (transfer->getResult(0).use_empty())
            continue;
          found.writes.push_back(&use);
          found.reads.push_back(&use); // Full-tensor superset.
          worklist.push_back(transfer->getResult(0));
        } else if (auto insertPoint = dyn_cast<tensor::InsertOp>(op)) {
          if (use.getOperandNumber() != 1) {
            found.unknown = true;
            continue;
          }
          found.writes.push_back(&use);
          found.reads.push_back(&use); // Untouched tensor elements survive.
          worklist.push_back(insertPoint.getResult());
        } else {
          found.unknown = true;
        }
      }
    }
    return found;
  };
  Uses readUses = gather(readArg), writeUses = gather(writeArg);
  bool unknown = readUses.unknown || writeUses.unknown;
  for (OpOperand *r : readUses.reads)
    for (OpOperand *w : writeUses.writes) {
      Operation *readOp = r->getOwner(), *writeOp = w->getOwner();
      if (areMutuallyExclusive(readOp, writeOp))
        continue;
      auto loops = enclosingLoops(readOp);
      auto writeLoops = enclosingLoops(writeOp);
      if (hasUnsupportedRepeat(readOp) || hasUnsupportedRepeat(writeOp)) {
        unknown = true;
        continue;
      }
      if (loops != writeLoops) {
        unsigned common = std::min(loops.size(), writeLoops.size());
        if (std::equal(loops.begin(), loops.begin() + common,
                       writeLoops.begin()) &&
            before(readOp, writeOp, dom)) {
          ArrayRef<scf::ForOp> allLoops =
              loops.size() >= writeLoops.size()
                  ? ArrayRef<scf::ForOp>(loops)
                  : ArrayRef<scf::ForOp>(writeLoops);
          auto nestedRead = compose(r, allLoops, readArg,
                                    /*isWrite=*/false);
          auto outerWrite = compose(w, allLoops, writeArg,
                                    /*isWrite=*/true);
          if (nestedRead && outerWrite &&
              llvm::all_of(nestedRead->size,
                           [](int64_t n) { return n >= 0; }) &&
              llvm::all_of(outerWrite->size,
                           [](int64_t n) { return n >= 0; }) &&
              outerIterationsDisjoint(*nestedRead, *outerWrite, allLoops,
                                      common))
            continue;
        }
        unknown = true;
        continue;
      }
      if (loops.empty() && before(readOp, writeOp, dom) &&
          !canReachViaCFG(writeOp, readOp))
        continue;
      // Solver contract: these two formal tensors refer to the same exact
      // zero-origin tensor at the caller. Compare their local coordinates.
      auto read = compose(r, loops, readArg, /*isWrite=*/false);
      auto write = compose(w, loops, writeArg, /*isWrite=*/true);
      if (!read || !write || read->size.size() != write->size.size() ||
          llvm::any_of(read->size, [](int64_t n) { return n < 0; }) ||
          llvm::any_of(write->size, [](int64_t n) { return n < 0; })) {
        unknown = true;
        continue;
      }
      bool sameInsertSourceDest =
          readOp == writeOp && isa<tensor::InsertSliceOp>(readOp) &&
          r->getOperandNumber() == 0 && w->getOperandNumber() == 1;
      if (staticDisjoint(*read, *write) ||
          (sameAccess(*read, *write) &&
           (before(readOp, writeOp, dom) || sameInsertSourceDest) &&
           (loops.empty() || independentIterations(*read, loops))))
        continue;
      if (!options.enablePresburger ||
          2 * loops.size() + read->size.size() > options.maxPresburgerDims) {
        unknown = true;
        continue;
      }
      bool validBounds = llvm::all_of(loops, [&](scf::ForOp loop) {
        auto lb = constant(loop.getLowerBound());
        auto ub = constant(loop.getUpperBound());
        auto step = constant(loop.getStep());
        return step && *step > 0 &&
               (!lb || *lb != std::numeric_limits<int64_t>::min()) &&
               (!ub || *ub != std::numeric_limits<int64_t>::min()) &&
               (lb || invariantBound(loop.getLowerBound(), loops)) &&
               (ub || invariantBound(loop.getUpperBound(), loops));
      });
      if (!validBounds) {
        unknown = true;
        continue;
      }
      bool overlap = false;
      for (unsigned k = 0; k < loops.size(); ++k) {
        overlap |= feasible(*read, *write, loops, k, false);
        if (isa<tensor::ExtractOp>(readOp) && isa<tensor::InsertOp>(writeOp) &&
            !sameAccess(*read, *write))
          overlap |= feasible(*write, *read, loops, k, false);
      }
      if (!before(readOp, writeOp, dom))
        overlap |= feasible(*read, *write, loops, -1, true);
      if (overlap) {
        if (read->exactSizes && write->exactSizes)
          return ConflictResult::Conflict;
        unknown = true;
      }
    }
  if (unknown) {
    ++stats.fallbacks;
    return ConflictResult::Conflict;
  }
  return ConflictResult::NoConflict;
}

} // namespace bishengir::bufferization

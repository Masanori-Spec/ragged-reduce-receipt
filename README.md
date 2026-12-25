# RaggedReduceReceipt

[配布ZIPをダウンロード](./RaggedReduceReceipt-v1.0.zip)。GitHubの「Code → Download ZIP」ではなく、この配布ZIPを使ってください。


**Prepare exact integer ragged-group reductions with explicit empty groups,
dtype proof and auditable legacy behavior.**

An inventory summary stores flat integer observations with CSR-style offset
boundaries, including repeated offsets for empty bins. Passing all group starts
directly to numpy.ufunc.reduceat does not represent empty groups: repeated
indices yield a singleton value, and a trailing empty group starts at the
array length and causes an index error. Even a numerically correct final
integer result can hide overflow in an intermediate reduction (e.g. products
ending with zero, or signed sums with cancellation).

RaggedReduceReceipt analyzes a finite explicit flat vector/offset contract,
compares the naive reduceat behavior, constructs a lossless nonempty-segment
start/scatter mapping, and selects the narrowest user-allowed integer
accumulator containing the exact possible subset extrema of every group.
If no allowed dtype passes that proof, it holds instead of returning a
wrapped or approximate reduction. The native NumPy consumer verifies the
entire digest-bound plan and actually executes compact reduceat plus scatter
and a validity mask. The original manifest and data are not edited.

Core is standard-library Python; free, offline, MIT. Native execution needs
an existing compatible NumPy installation.

## Existing API and practical difference

Primary sources:

- [NumPy 2.3 ufunc.reduceat](https://numpy.org/doc/2.3/reference/generated/numpy.ufunc.reduceat.html)
  on last segment ending at the axis length, singleton behavior when the
  next index is not greater, and index bounds.
- [NumPy 2.3 ufunc.reduce](https://numpy.org/doc/2.3/reference/generated/numpy.ufunc.reduce.html)
  on dtype and identities, including no identity for minimum/maximum.
- [NumPy 2.3 sum](https://numpy.org/doc/2.3/reference/generated/numpy.sum.html)
  on modular integer arithmetic without overflow errors.
- [NumPy 2.3 data type promotion](https://numpy.org/doc/2.3/reference/arrays.promotion.html)
  on sum/prod's integer accumulator promotion.

NumPy supplies the authoritative native reduction primitives; existing Python
code can also reduce each slice independently. Neither primitive alone
accepts this explicit ragged layout with repeated offsets, reports how the
naive reduction changes source membership even when values accidentally
match, selects a user-allowed dtype under exact subset-range evidence,
creates an empty-aware compact start/scatter mapping, and checks its inverse
layout receipt. This is the finite planning/audit workflow being added.
No NumPy source code is bundled.

## Run

From the extracted folder. The planner needs Python 3.10+ (3.12.16 and
3.13.5 tested). Native consumer verified with the already-installed
NumPy 2.3.5/Python 3.12.16 and NumPy 2.2.4/Python 3.13.5 on 64-bit Linux,
no network/package installation.

    python ragged_reduce_receipt.py inspect examples/01-middle-empty/manifest.json
    python ragged_reduce_receipt.py plan examples/01-middle-empty/manifest.json review-out
    python numpy_consumer.py examples/01-middle-empty/manifest.json review-out/plan.json native-result.json
    python ragged_reduce_receipt.py restore-layout review-out/plan.json restored-layout.json

Example 01 values are 12,3,7; group offsets [0,2,2,3]. A naive add.reduceat
with starts [0,2,2] produces 15,7,7: the empty middle group receives
one item despite its zero length. Compact plan starts [0,2], scatter [0,2]
produces 15,0,7 when empty_policy=identity. The middle group's mathematical
result is zero, not the misplaced value 7. The original boundaries and group
IDs reconstruct exactly; the original data remains unchanged.

Plan exit 0/ready creates report.json, plan.json and exact-values.json in a
new directory. Exit 3/hold creates report only (no executable plan).
Exit 2/refused covers invalid/unsupported inputs, digest mismatch, existing
output path, native mismatch or other input/output errors. Inspect prints
report as JSON without writing; its exit code distinguishes ready/hold.
restore-layout creates a new file with original group IDs and boundaries,
not a serialized copy of the entire input manifest. All output paths must
not exist; original inputs are never overwritten.

numpy_consumer.py receives the exact original manifest and plan, validates
the receipt and recomputes the entire plan from the manifest, and only then
executes the native compact reduction. It refuses a changed manifest/plan,
uses the original declared source dtype, the selected explicit accumulator,
and an independent boolean validity mask. It verifies native values, dtype,
shape and unchanged source bytes. No NumPy package is installed by this
application.

## Manifest

See examples/01-middle-empty/manifest.json:

    {
      "profile": "numpy-2.2-2.3-64bit-integer-ragged-reduceat",
      "source_dtype": "int16",
      "reducer": "add",
      "legacy_dtype": "auto",
      "allowed_accumulators": ["int8", "uint8", "int16", "int64"],
      "empty_policy": "identity",
      "values": ["12", "3", "7"],
      "offsets": [0, 2, 2, 3],
      "groups": ["input", "empty", "other"]
    }

Exact nine fields; all fixtures synthetic. Integer values are canonical
decimal strings to preserve uint64 and int64 values through JSON tooling
without JavaScript number precision loss. No leading zeros, plus sign, -0,
exponent, float, whitespace or non-ASCII digits. Values must fit declared
source dtype. Supported dtypes: int8/16/32/64 and uint8/16/32/64.
Reducers add, multiply, minimum, maximum. Legacy dtype explicit supported
integer or auto (64-bit platform: add/multiply promote signed/unsigned to
int64/uint64; minimum/maximum keep source dtype). This observes the naive
reduceat of all starts, not a full legacy program or out= argument.
Allowed accumulators is a nonempty unique list of up to eight dtypes;
no implicit widening beyond permission.

Offsets are nondecreasing integer boundaries, length group_count+1,
first0, last equal to vector length, within bounds. Duplicate boundaries
represent actual empty groups. Unique group IDs: ASCII letter first then
ASCII letters/digits/_/- max40. One to128 groups, zero to192 flat values,
manifest/plan up to256KiB. Empty policy:
- identity: empty add = 0, empty multiply = 1, valid=true.
- missing: empty output = JSON null, valid=false independently of any numeric
  sentinel. Required for minimum/maximum (no identity).
An all-empty manifest is valid and never calls native reduceat on an empty
input. Underlying missing array slots are zero-filled but **only** the
separate mask is authoritative. Output values are decimal strings or null,
plus validity booleans, dtype and ordered group IDs.

Wrong field types, duplicate keys, offsets gaps/overlap/noncoverage,
unrepresentable inputs or malformed plans are refused; no approximate fallback.

## Exact range proof and plan

For a nonempty add group, extrema over all subsets (including the empty
subset) are the sum of negative elements and sum of positive elements.
For multiply, start with min=max=1 (empty product). Each next factor v can
be absent or included; exact new extrema are min/max of previous min/max
and their products with v. Integer multiplication by fixed v is monotone
or antitone, so extremes alone suffice. This retains the values of subsets
that omit zero: a final product of zero does not hide an overflowing
nonzero subproduct. The independent oracle also uses a separate negative
parity/magnitude argument and brute-force subsets to validate these formulas.
For minimum/maximum all nonempty partial results are source values, so
their range is min..max of the group. Empty results use the explicit policy.

Union the group ranges, including inputs and applicable identities.
Choose an allowed dtype whose integer range contains both extrema. Such a
dtype can represent every input and every intermediate subset sum/product,
including intermediate results of any binary reassociation of disjoint
subsets of this group. This sufficient proof is deliberately stronger than
checking the final value or simulating one sequential accumulation order.
It does not claim that a failing dtype necessarily overflows in NumPy's
actual reduction order, or certify arbitrary implementation internals beyond
ordinary integer add/multiply/minimum/maximum arithmetic. If only the final
value fits, do not treat that as a proof.

Among qualified dtypes choose minimum storage width, prefer the source
signedness at equal width, then lexical dtype name. No time/memory speedup
claim. Hold when none fit. JSON stores exact results and extrema as
decimal strings; the supported finite limit keeps exact large products
representable in the report.

Remove empty groups only from the reduction invocation. Keep their original
indices in the result scatter and explicit empty_indices. Consecutive
nonempty starts are strictly increasing, and the next nonempty start
equals the preceding nonempty group's end because intervening empty offsets
are identical. The last nonempty group ends exactly at flat vector length.
Therefore one reduceat over the compressed starts reduces the original
nonempty slices without copying/reordering data or adding sentinel elements.
Scatter outputs back to their original group indices; fill valid identities
or leave masked missing slots. All group IDs/order and membership retained.

plan.json binds exact manifest SHA-256 and layout SHA-256 (deterministic JSON
of groups and offsets), dtype/reducer/mask policy, vector length, ordered group
IDs, starts, scatter and empty indices. restore-layout fills missing group
starts from the right using the next nonempty start or the terminal length
and verifies the reconstructed layout hash. It is an inverse for the
layout mapping, not an inverse of aggregate values or whole input bytes.
A layout-only receipt does not authorize executing an altered dtype, so the
consumer independently recomputes the entire plan against the original
manifest. SHA-256 checks integrity, not authenticity or input business meaning.

## Legacy diagnostic distinctions

If any naive start is out of range (including trailing empties), the whole
legacy operation is marked index-error, matching native reduceat. Otherwise
report per group:
- actual legacy slice, typed result, exact mathematical result over that
  actual slice, source-cast safety and any-order range safety;
- correct logical membership, logical result match, result drift over
  the *actual* legacy slice, and accidental match (same logical numeric
  value despite wrong membership).
The typed legacy integer result is modeled by modular conversion and
arithmetic in the legacy dtype, not silent acceptance as the exact answer.
Unsafe range but correct result is distinguished from observed numerical
drift. Membership mismatch persists even if zero or one happens to match the
empty identity.

## Reproduce

36 synthetic examples in examples/INDEX.json (32 ready,4 hold), containing
actual manifest, naive native result or index error, report, ready plan,
exact values, native consumer result and restored layout. Examples:
middle/leading/trailing/all-empty groups, accidental identity match,
missing min/max, hidden cancellation/zero, signed asymmetric minimum,
uint64 maximum, dtype-cast ordering change and too-small allowed dtypes.

    python -B tests/oracle.py
    python -B tests/guards.py
    python -B tests/external_cli.py

Independent oracle uses explicit subset enumeration (small groups) and
separate product parity/magnitude formula, independent dtype ranges from
NumPy iinfo, and native per-slice ufunc.reduce versus compressed reduceat
consumer. Native naive reduceat is executed and checked separately.

Reports under verification/:

- 300 contracts,4140 flat values,1275 groups/347 empty groups,
  1424 candidate dtype checks;1580 exhaustive subset groups/261678 subset
  values,1300 additional extrema cases. 210 ready/90 hold,210 native compact
  consumers/904 groups,625 native individual reductions,210 exact inverse
  layouts,217 masked and62 identity empty results,12 all-empty plans.
- Legacy:230 successful calls/916 result rows and70 index errors;
 159 membership mismatches (9 accidental result matches),402 unsafe-range
 rows (78 unsafe-range but equal mathematical slice result),324 observed
 segment value drifts.
- 195 actual CLI calls,47 manifest refusals,26 layout refusals,5 tampered
 executable plans/1 changed manifest refused,3 exclusive output checks,
 30 inspect,26 actual native consumer/26 layout inverse calls.
- 36 actual CLI plans,32 ready/4 hold,36 native legacy calls,8 errors,
 73 native result groups (29 empty),44 independent native per-slice
 reductions and32 actual native consumer/32 inverse calls.

Python 3.12.16/NumPy 2.3.5 and Python 3.13.5/NumPy 2.2.4 produce identical
all-example output and verification reports. To regenerate examples, run
tests/fixtures.py in a fresh copy without an examples folder.

## Limits

Only one-dimensional explicit ragged integer vectors, supported reducers,
finite data and fixed integer dtypes. No floating point, decimals, NaNs,
object dtype, multidimensional axes, CSR matrix duplicate handling, arbitrary
reducers, out=, broadcasting, user-defined ufuncs or full upstream workflow
integration. The proof is for the given group membership and integer arithmetic;
it does not verify that business group boundaries or units are correct.
Other platforms/NumPy versions, workload speed/memory savings, real adoption
or customer demand are unverified. Use synthetic data; no real records or
secrets are required.

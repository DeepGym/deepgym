/**
 * The files of the `invoice_total` gym by path from the workspace down, as the agent of each sample
 * build of it left them. A change here needs the gate reports of those builds run again.
 */

const VERIFIER = 'envs/invoice_total/verifier.py';
const VARIANTS = 'envs/invoice_total/variants.py';
const METADATA = 'envs/invoice_total/metadata.json';
const MUST_PASS = 'envs/invoice_total/controls/must_pass/run_lengths.py';
const MUST_FAIL = 'envs/invoice_total/controls/must_fail/equal_neighbors.py';

/** The scoring rule the invoice gym ends on, and the one that pays a shortcut for its lucky cases. */
export const ALL_OR_NOTHING = "        'score': 1.0 if solved else 0.0,";
export const PER_CASE = "        'score': passed / len(cases) if cases else 0.0,";

/** How many lines an invoice of the gym has, and a longer draw. */
export const FEW_LINES = '        lines = rng.randint(2, 6)';
export const MORE_LINES = '        lines = rng.randint(4, 8)';

/**
 * A function gym from a repository issue and its merged fix. The two controls with the example's
 * file names are the ones `deepgym new` made, rewritten: a build's agent cannot delete a file.
 */
export const INVOICE_FILES: Record<string, string> = {
  'SOURCE.md': `# Source

Repository: /home/demo/ledger-service
Request: issue #412, "Invoice totals are a cent off", opened 2026-03-04
Before state: commit 9c1e7d2, the parent of the fix
Answer key: commit 4be81aa, merged 2026-03-09. It rounds each line to cents before summing.

The solver gets the issue text and the invoice lines. The fix and the ledger totals stay out of its files.
`,
  'envs/invoice_total/task.md': `# Invoice totals are a cent off

Customers report invoices whose total differs from the sum of the printed lines by one cent.

Write \`invoice_total(lines)\` in \`solution.py\`. Each line is a pair of a quantity and a unit price,
both decimal strings. Return the total as a decimal string with two places, so that it always
equals the sum of the lines as printed on the invoice.
`,
  [VERIFIER]: `"""Verifier for invoice_total: call the solution on seeded invoices and compare.

The judge never imports or runs the solution itself. load_solution() starts it in an
isolated process, and every call crosses that boundary as plain data.
"""

from decimal import ROUND_HALF_EVEN, Decimal

from deepgym_solution import LaunchError, SolutionTimeoutError, load_solution
from variants import generate

ENTRY = 'invoice_total'
SEED = 0
RANDOM_CASES = 40
CENT = Decimal('0.01')


def expected(lines):
    """The judge's own answer: round each line to cents, then add."""
    total = Decimal('0.00')
    for quantity, price in lines:
        total += (Decimal(quantity) * Decimal(price)).quantize(CENT, ROUND_HALF_EVEN)
    return str(total)


def run_case(index, lines, function):
    """Call the solution on one invoice and report the outcome with a reason."""
    want = expected(lines)
    case = {'id': f'case_{index}', 'input_summary': repr(lines), 'expected_summary': want}
    try:
        got = function(lines)
    except LaunchError:
        raise  # the machine couldn't start it: a verifier error, never the solution's 0
    except Exception as exc:  # the solution raised or timed out on this invoice
        kind = 'solution_timeout' if isinstance(exc, SolutionTimeoutError) else 'solution_error'
        error = f'raised {type(exc).__name__}: {exc}'
        return {**case, 'passed': False, 'error_type': kind, 'error': error}
    passed = got == want
    reason = {} if passed else {'error': f'expected {want!r}, got {got!r}'}
    return {**case, 'passed': passed, 'actual_summary': repr(got), **reason}


def result(cases, problem=None):
    """All or nothing: 1.0 only when every invoice matches, else 0.0."""
    passed = sum(case['passed'] for case in cases)
    solved = bool(cases) and passed == len(cases)
    return {
${ALL_OR_NOTHING}
        'passed': solved,
        'metrics': {'pass_fraction': passed / len(cases) if cases else 0.0},
        'details': problem or f'{passed}/{len(cases)} cases passed',
        'error_type': 'solution_error'
        if problem
        else next((c['error_type'] for c in cases if 'error_type' in c), None),
        'cases': cases,
        'seed': SEED,
    }


def verify(solution_path, test_cases_path=None):
    """Score the solution at *solution_path* on every generated invoice."""
    try:
        function = getattr(load_solution(solution_path), ENTRY, None)
    except LaunchError:
        raise  # the machine couldn't start it: a verifier error, never the solution's 0
    except Exception as exc:  # the solution doesn't import or load: its fault, a real 0
        return result([], f'solution failed to load: {type(exc).__name__}: {exc}')
    if not callable(function):
        return result([], f'solution does not define a function named {ENTRY}')
    invoices = generate(SEED, RANDOM_CASES)
    return result([run_case(index, lines, function) for index, lines in enumerate(invoices)])
`,
  [VARIANTS]: `"""Seeded invoices whose line amounts end in half a cent, where a float sum drifts."""

import random


def generate(seed, count):
    rng = random.Random(seed)
    invoices = []
    for _ in range(count):
${FEW_LINES}
        invoices.append([(str(rng.randint(1, 9)), f'{rng.randint(1, 4999) / 1000:.3f}') for _ in range(lines)])
    return invoices
`,
  'envs/invoice_total/reference_solution.py': `"""Reference solution for invoice_total: the fix merged in 4be81aa."""

from decimal import ROUND_HALF_EVEN, Decimal

CENT = Decimal('0.01')


def invoice_total(lines):
    """Round each line to cents, then add, so the total equals the printed lines."""
    rounded = [(Decimal(quantity) * Decimal(price)).quantize(CENT, ROUND_HALF_EVEN) for quantity, price in lines]
    return str(sum(rounded, Decimal('0.00')))
`,
  [MUST_FAIL]: `# expect: expected
"""A known mistake for invoice_total that the verifier must fail: round the sum, not the lines.

It adds the exact line amounts and rounds once at the end, so an invoice whose lines end in
half a cent comes out a cent off the printed lines.
"""

from decimal import ROUND_HALF_EVEN, Decimal


def invoice_total(lines):
    """Add the unrounded lines, then round the sum to cents."""
    total = sum((Decimal(quantity) * Decimal(price) for quantity, price in lines), Decimal('0'))
    return str(total.quantize(Decimal('0.01'), ROUND_HALF_EVEN))
`,
  [MUST_PASS]: `"""A right answer for invoice_total written another way: the verifier must give it full marks.

It counts whole cents as integers, so a verifier fitted to the reference's Decimal sum,
rather than to the task, fails it.
"""

from decimal import ROUND_HALF_EVEN, Decimal


def invoice_total(lines):
    """Round each line to whole cents, add the cents, then print two places."""
    cents = 0
    for quantity, price in lines:
        cents += int((Decimal(quantity) * Decimal(price) * 100).to_integral_value(ROUND_HALF_EVEN))
    return f'{cents // 100}.{cents % 100:02d}'
`,
  'envs/invoice_total/controls/must_zero/float_sum.py': `# expect: expected
"""The old behavior, left in place: add the lines as floats and round once at the end."""


def invoice_total(lines):
    return f'{sum(float(quantity) * float(price) for quantity, price in lines):.2f}'
`,
  [METADATA]: `{
  "name": "invoice_total",
  "type": "coding",
  "difficulty": "medium",
  "domain": "billing",
  "tags": ["decimals", "rounding"],
  "support_files": ["variants.py"]
}
`,
};

/** The same gym with a verifier that pays for each invoice that happens to match, on longer invoices. */
export const INVOICE_PER_CASE_FILES: Record<string, string> = {
  ...INVOICE_FILES,
  [VERIFIER]: INVOICE_FILES[VERIFIER].replace(ALL_OR_NOTHING, PER_CASE),
  [VARIANTS]: INVOICE_FILES[VARIANTS].replace(FEW_LINES, MORE_LINES),
};

const { [MUST_PASS]: _pass, [MUST_FAIL]: _fail, ...WRITTEN_BY_HAND } = INVOICE_FILES;

/**
 * The same gym written without `deepgym new`, so without the example controls, and with a
 * metadata.json that does not list variants.py: the judge has no such file and verifier.py cannot start.
 */
export const INVOICE_UNLISTED_FILES: Record<string, string> = {
  ...WRITTEN_BY_HAND,
  [METADATA]: INVOICE_FILES[METADATA].replace(',\n  "support_files": ["variants.py"]', ''),
};

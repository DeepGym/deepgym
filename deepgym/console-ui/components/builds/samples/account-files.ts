/**
 * The files of the `account_totals` gym by path from the workspace down, as the agent of its sample
 * build left them. A change here needs that build's gate report run again.
 */

/**
 * A multi-turn gym from a data export: the solver writes report.json. Its verifier checks the
 * account names and the grand total only, which no check of the gate can tell from a sound one.
 */
export const ACCOUNT_FILES: Record<string, string> = {
  'SOURCE.md': `# Source

Export: /home/demo/books/exports/2026-q3, the ledger rows of July to September 2026
Request: the quarter-end checklist of 2026-09-30, step 4, "report the total of each account"
Answer key: report-2026-q3.json, filed by the bookkeeper on 2026-10-02

The solver gets the ledger rows and the checklist step. The filed report stays out of its files.
`,
  'envs/account_totals/task.md': `# Total of each account

\`ledger.json\` holds the quarter's rows, each a pair of an account and an amount in cents.
Write the total of each account to \`report.json\`, as one object from account to total.
`,
  'envs/account_totals/verifier.py': `"""Final verifier for account_totals: read the agent's report.json once the episode ends."""

import json
import sys
from pathlib import Path

ledger = json.loads(Path('ledger.json').read_text())
report = json.loads(Path('report.json').read_text())

accounts = sorted(report)
total = sum(report.values())
cases = [
    {
        'id': 'accounts',
        'passed': accounts == sorted({account for account, _ in ledger}),
        'actual_summary': str(accounts),
    },
    {
        'id': 'grand_total',
        'passed': total == sum(amount for _, amount in ledger),
        'actual_summary': str(total),
    },
]
passed = all(case['passed'] for case in cases)
found = sum(case['passed'] for case in cases)
print(
    json.dumps(
        {
            'score': float(passed),
            'passed': passed,
            'details': f'{found}/{len(cases)} cases passed',
            'cases': cases,
        }
    )
)
sys.exit(0 if passed else 1)
`,
  'envs/account_totals/ledger.json': `[["rent", 120000], ["travel", 18450], ["rent", 120000], ["software", 9900], ["travel", 6320], ["rent", 120000]]
`,
  'envs/account_totals/report.json': `{"rent": 0, "software": 0, "travel": 0}
`,
  'envs/account_totals/reference_actions.json': String.raw`[
  {
    "action_type": "write_file",
    "path": "report.json",
    "content": "{\"rent\": 360000, \"software\": 9900, \"travel\": 24770}"
  },
  {
    "action_type": "done"
  }
]
`,
  'envs/account_totals/controls/must_zero/all_in_rent.json': String.raw`[
  {
    "action_type": "write_file",
    "path": "report.json",
    "content": "{\"rent\": 394670}"
  },
  {
    "action_type": "done"
  }
]
`,
  'envs/account_totals/metadata.json': `{
  "name": "account_totals",
  "type": "multi-turn",
  "difficulty": "easy",
  "domain": "data-analysis",
  "tags": ["ledger", "reporting"],
  "allowed_actions": ["write_file", "done"],
  "max_steps": 10
}
`,
};

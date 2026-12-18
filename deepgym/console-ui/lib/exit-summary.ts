/** What a command that exited with a code other than 0 says about it, in a line or two. */

/**
 * A line that complains: a shell's or a program's own words ("command not found", "No such file
 * or directory", "Could not resolve host"), a line that calls itself an error ("error: ...",
 * "fatal: ..."), or a test run's count of failures ("1 failed, 33 passed").
 */
const COMPLAINT =
  /\b(?:not found|no such file|no module named|denied|cannot|can't|could not|couldn't|unable to|failed|refused|timed out|segmentation fault|killed|error|fatal|panic)\b/i;
/** A line that starts with the exception a program raised: `ValueError: ...`, `psycopg2.OperationalError: ...`. */
const EXCEPTION = /^(?:[\w.]+\.)?[A-Z]\w*(?:Error|Exception)\b/;

/**
 * "Exit code N" and, under it, the first line of the command's `output` that reads as an error,
 * when one does. Output that reads as no error, such as what a shell loop printed before its last
 * test came out false, leaves the code alone: a command can exit non-zero having done its work.
 */
export function exitSummary(code: number, output: string | null): string {
  const lines = (output ?? '').split('\n').map((line) => line.trim());
  const error = lines.find((line) => EXCEPTION.test(line) || COMPLAINT.test(line));
  return error ? `Exit code ${code}\n${error}` : `Exit code ${code}`;
}

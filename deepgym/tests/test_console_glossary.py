"""GET /api/glossary: the library's own words for error types, termination reasons and checks."""

from pathlib import Path

from deepgym.glossary import (
    MODEL_FAULT_WORDS,
    NO_VERDICT_REASONS,
    TERMINATION_WORDS,
    no_verdict_reason,
)
from deepgym.qa.report import CHECK_WORDS
from tests.console_client import make_client


def test_the_glossary_serves_the_library_words(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        response = client.get('/api/glossary')

    assert response.status_code == 200
    glossary = response.json()
    assert glossary['checks'] == CHECK_WORDS
    assert glossary['terminations'] == TERMINATION_WORDS
    assert glossary['error_types'] == {
        name: {'verdict': MODEL_FAULT_WORDS.get(name), 'no_verdict': no_verdict_reason(name)}
        for name in MODEL_FAULT_WORDS.keys() | NO_VERDICT_REASONS.keys()
    }


def test_both_texts_are_served_so_a_run_without_a_verdict_never_reads_as_graded(
    tmp_path: Path,
) -> None:
    with make_client(tmp_path) as client:
        error_types = client.get('/api/glossary').json()['error_types']

    # A model fault has a verdict unless the verifier exited 2: then it reads as its error.
    assert error_types['patch_apply_failed'] == {
        'verdict': MODEL_FAULT_WORDS['patch_apply_failed'],
        'no_verdict': NO_VERDICT_REASONS['verifier_error'],
    }
    # Any other error type never comes with a verdict.
    assert error_types['timeout'] == {'verdict': None, 'no_verdict': NO_VERDICT_REASONS['timeout']}

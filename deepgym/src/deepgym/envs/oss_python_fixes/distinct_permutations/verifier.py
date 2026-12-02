from grading import grade


def verify(solution_path: str, test_cases_path: str | None = None) -> dict:
    return grade(solution_path)

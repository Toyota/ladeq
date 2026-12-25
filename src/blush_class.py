from pathlib import Path
from agents import Agent, Runner, FileSearchTool, ModelSettings
from openai.types.shared import Reasoning
from pydantic import BaseModel, Field
from openai import OpenAI
import time

class AnalysisResult(BaseModel):
    theory: str = Field(
        description="theory to be calculated in given quantum chemistry code"
    )
    analysis: str = Field(
        description="analysis for given source code of quantum chemistry code"
    )


class Suggestion(BaseModel):
    approximation: str = Field(
        description="suggest approximation method against given theory"
    )
    pseudo_code: str = Field(
        description="pseudo code for suggested approximation method"
    )
    summary: str = Field(
        description="short summary of the suggested approximation method"
    )


class ReviewerComment(BaseModel):
    novelty: float = Field(
        description="float score from 0 to 1 evaluating the novelty of the suggested method"
    )
    implementability: float = Field(
        description="float score from 0 to 1 evaluating the implementability of the suggested method"
    )
    speedup: float = Field(
        description="float score from 0 to 1 evaluating the speedup of the suggested method"
    )
    reasoning: str = Field(description="detailed reasoning for given scores")

# analyze quantum chemistry code
def analyze_given_code(qc_analyst_agent: Agent, out_dir: Path, code_path, log_path) -> AnalysisResult:
    with open(code_path, mode='r') as f:
        code = f.read()
    with open(log_path, mode='r') as f:
        log = f.read()
    
    USER_PROMPT = f"""You try to analyze given quantum chemistry calculation code.
First, please specify the theory to be calculated in given code.
Second, please analyze its computational cost in detail from debug log.

Given code:
{code}

Debug log:
{log}
"""
    Path(out_dir/"user_prompt.txt").write_text(USER_PROMPT)
    result = Runner.run_sync(qc_analyst_agent, input=USER_PROMPT)
    analyze_result = result.final_output
    report_analysis = f"""Theory: {analyze_result.theory}
Analysis:
{analyze_result.analysis}
"""
    analysis_path = "analysis_report.txt"
    Path(out_dir / analysis_path).write_text(report_analysis)
    return report_analysis


# suggest new approximation method
def suggest_approximation_method(
    qc_researcher_agent: Agent,
    report_analysis: str,
    out_dir: Path,
    code_path,
    past_suggestions: list = [],
) -> Suggestion:
    with open(code_path, mode='r') as f:
        code = f.read()

    if past_suggestions:
        past_suggest_text = "\n".join(
            [
                f"Past Suggestion {i + 1}:\n{suggestion}"
                for i, suggestion in enumerate(past_suggestions)
            ]
        )
        suggest_text = f"""Here are past suggestions for your reference:\n{past_suggest_text}\n
Now, please suggest new approximation method which is different from the past suggestions and its cost is less than original cost.
Please propose new approximation method that, to the best of current knowledge, have not been previously reported in the field of computational chemistry."""
    else:
        suggest_text = """Now, Please suggest new approximation method which cost is less than original cost.
Please propose new approximation method that, to the best of current knowledge, have not been previously reported in the field of computational chemistry."""

    USER_PROMPT = f"""Your task is to develop a new approximation method for the provided quantum-chemistry computation code.”

The analysis report for the given code is as follows:
{report_analysis}

{suggest_text}

The given code is here.
{code}

Please suggest one possible method with pseudo code.

Please write the approximation method in `approximation`.
Please write pseudo code in markdown format for `pseudo_code`.
Please summarize your approximation method in short sentences as well for `summary`.
"""

    Path(out_dir/"user_prompt.txt").write_text(USER_PROMPT)
    result = Runner.run_sync(qc_researcher_agent, input=USER_PROMPT)
    suggestion = result.final_output

    approximation = suggestion.approximation
    pseudo_code = suggestion.pseudo_code
    summary = suggestion.summary

    Path(out_dir / "approximation.txt").write_text(approximation)
    Path(out_dir / "pseudocode.md").write_text(pseudo_code)
    Path(out_dir / "summary.txt").write_text(summary)
    return suggestion


# review suggested method
def review_suggested_method(
    qc_reviewer_agent: Agent, approximation: str, pseudo_code: str, out_dir: Path
) -> ReviewerComment:
    USER_PROMPT = f"""Carefully read the given approximation method and its pseudocode.
Then, evaluate each of the following items with a decimal score between 0 and 1.

approximation method:
{approximation}

pseudocode:
{pseudo_code}

Please evaluate the following three items:
1. Novelty (Investigate whether the proposed method has already been implemented. The higher the novelty, the closer the score should be to 1.)
2. Implementability (When integrating the proposed method/pseudocode into the original codebase, judge implementability based on implementation difficulty—e.g., likelihood of bugs, amount of additional code, etc. The easier it is to implement, the closer the score should be to 1.)
3. Speedup (Compare the computational complexity of the original code with that of the proposed method, and assess the degree of acceleration. The greater the speedup, the closer the score should be to 1.)

Please also explain why you assigned each score in detail as you can as possible. For Novelty, if existing or similar methods already exist, include references with enough detail to identify them (e.g., author(s), title, venue/year, DOI, arXiv ID, or repository URL).
"""

    result = Runner.run_sync(qc_reviewer_agent, input=USER_PROMPT)
    comment = result.final_output

    reviewer_comment = f"""Reviewer Comment:
Novelty Score: {comment.novelty}
Implementability Score: {comment.implementability}
Speedup Score: {comment.speedup}
Reasoning:
{comment.reasoning}
"""

    reviewer_path = "reviewer_comment.txt"
    Path(out_dir / reviewer_path).write_text(reviewer_comment)
    return comment

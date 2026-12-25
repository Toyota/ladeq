import time
from pathlib import Path
from agents import Agent, Runner, ModelSettings
from pydantic import BaseModel, Field

import helper

class FirstImplementation(BaseModel):
    explanation: str = Field(description="explanation for the implementation code")
    diff: str = Field(description="difference from the original code")


class DebugAnalysis(BaseModel):
    is_debug_print_enough: bool = Field(
        description="whether the debug printing is enough to examine whether the approximation method is functioning correctly"
    )
    analysis: str = Field(
        description="analysis of whether the debug logs indicate that the approximation method is functioning correctly"
    )
    updated_diff: str = Field(
        description="the diff code updated to add the debug function to examine whether the approximation method is functioning correctly"
    )


class ApproximationAnalysis(BaseModel):
    is_approximation_enough: bool = Field(
        description="whether the approximation method was used effectively based on the debug logs"
    )
    analysis: str = Field(
        description="analysis of whether the approximation method was used effectively based on the debug logs"
    )
    updated_diff: str = Field(
        description="the diff code updated to make the approximation method effective"
    )

def introduce_approximation(
        qc_implementer_agent: Agent, out_dir: Path, original_code: str, approximation_method: str, max_impl_repetition: int, 
):
    USER_PROMPT = f"""
Your task is to implement the given approximation method into the given original code.
    
original code:
```
{original_code}
```
    
approximation method:
```
{approximation_method}
```
    
Set the approximation as the default behavior in the implementation.
You have to add debug mode to observe approximation effects by setting a flag `debug` in the `run` function.
You also have to add approximation mode to observe approximation effects by setting a flag `approximate` in the `run` function.
Set the approximation as the default behavior in the implementation.
Please leave IO handling parts as it is, and only implement the core part of the approximation method.
{helper.DIFF_FORMAT_INSTRUCTION}
Describe diff code to the original code in `diff`.
You also need to explain how your implementation works in `explanation`.
    """
    user_prompt_file_name = "user_prompt.txt"
    Path(out_dir/user_prompt_file_name).write_text(USER_PROMPT)
    success_flag = False
    for it in range(max_impl_repetition):
        print(f"Implementation trial: {it + 1}/{max_impl_repetition}")
        st = time.time()

        result = Runner.run_sync(qc_implementer_agent, input=USER_PROMPT)
        impl_result = result.final_output
    
        impl_explanation = impl_result.explanation
        diff_code = impl_result.diff
        impl_code_file_name = "implemented_code.py"
        impl_explanation_file_name = "explanation.txt"
        impl_diff_file_name = "updated_diff_code.txt"
    
        Path(out_dir / impl_explanation_file_name).write_text(impl_explanation)
        Path(out_dir / impl_diff_file_name).write_text(diff_code)
        try:
            impl_code = helper.apply_patch(
                original_code_str=original_code,
                patch_str=diff_code,
            )
            Path(out_dir / impl_code_file_name).write_text(impl_code)
            success_flag = True
        except Exception as e:
            print("Error in applying patch:", e)
        et = time.time()
        print(f"⏱️ Time: {et - st:.2f} sec")
        if success_flag:
            break
    if success_flag:
        return [user_prompt_file_name, impl_code_file_name, impl_diff_file_name, impl_explanation_file_name]
    else:
        raise RuntimeError
   
def introduce_debug_print(
        qc_debug_agent: Agent, out_dir: Path, impl_code: str, approximation_method: str, log_file_names, error_file_names, max_impl_repetition: int, 
):
    st = time.time()
        
    USER_PROMPT = f"""
Your task is judge whether the debug logs are sufficient to verify the performance of the approximation method.
If you judge the debug logs are sufficient, respond with `is_debug_print_enough` as True and provide an analysis in `analysis`.
    
You will be given the current runtime logs, both with and without debug mode enabled and both with and without the approximation mode enabled.
    
runtime logs(with debug and with approx. mode):
```
{(out_dir / log_file_names[0]).read_text()}
```

runtime logs(with debug and without approx. mode):
```
{(out_dir / log_file_names[1]).read_text()}
```

runtime logs(witout debug and with approx. mode):
```
{(out_dir / log_file_names[2]).read_text()}
```

runtime logs(without debug and without approx. mode):
```
{(out_dir / log_file_names[3]).read_text()}
```

runtime errors(with debug and with approx. mode):
```
{(out_dir / error_file_names[0]).read_text()}
```

runtime errors(with debug and without approx. mode):
```
{(out_dir / error_file_names[1]).read_text()}
```

runtime errors(witout debug and with approx. mode):
```
{(out_dir / error_file_names[2]).read_text()}
```

runtime errors(without debug and without approx. mode):
```
{(out_dir / error_file_names[3]).read_text()}
```

You try to implement the approximation method into the original code.
The above logs and errors are the results of the implementation.
You need to make diff code by adding debug function to examine whether the approximation method is functioning correctly.

The current implementation code is as follows:
```
{impl_code}
```

approximation method:
```
{approximation_method}
```

If the above debug logs are not sufficient, your task is to add debug function to examine whether the approximation method is functioning correctly.

Do not determine whether the approximation method is effective in this task. Instead, add as many debug prints as reasonably possible to help verify the effectiveness of the approximation method. Avoid producing overly large logs—do not dump entire matrices or similarly large data structures. Examples of debug information to add are listed below.
- Execution-time profile per processing block
- Number of iterations (loops) to reach convergence
- Matrix sizes
Additionally, perform any supplementary profiling and print-based debugging appropriate to the characteristics of the approximation.

Please take care that you can change pyscf logger level by changing verbose such as verbose=logger.DEBUG1.

{helper.DIFF_FORMAT_INSTRUCTION}
Describe diff code to add the debug function to examine whether the approximation method is functioning correctly in `updated_diff`.
If the debug logs are sufficient to verify the performance of the approximation method, respond with `is_debug_print_enough` as True and provide an analysis in `analysis`.
Describe why you made those changes in `analysis`.
    """
    user_prompt_file_name = "user_prompt.txt"
    Path(out_dir/user_prompt_file_name).write_text(USER_PROMPT)
    success_flag = False
    for i in range(max_impl_repetition):
        print(f"Implementation trial: {i + 1}/{max_impl_repetition}")
        st = time.time()
        
        result = Runner.run_sync(qc_debug_agent, input=USER_PROMPT)
        analysis_file_name = "debug_analysis.txt"
        impl_code_file_name = "implemented_code.py"
        updated_diff_file_name = "updated_diff_code.txt"
        updated_diff_code = result.final_output.updated_diff
    
        Path(out_dir / analysis_file_name).write_text(result.final_output.analysis)
        Path(out_dir / updated_diff_file_name).write_text(updated_diff_code)
        try:
            updated_impl_code = helper.apply_patch(
                original_code_str=impl_code,
                patch_str=updated_diff_code,
            )
            Path(out_dir / impl_code_file_name).write_text(updated_impl_code)
            success_flag = True
        except Exception as e:
            print("Error in applying patch:", e)
        et = time.time()
        print(f"⏱️ Time: {et - st:.2f} sec")
        if success_flag:
            break
    if success_flag:
        return result.final_output.is_debug_print_enough, [user_prompt_file_name, impl_code_file_name, analysis_file_name, updated_diff_file_name]
    else:
        raise RuntimeError

def make_approx_effective(
        qc_approx_agent: Agent, out_dir: Path, impl_code: str, approximation_method: str, log_file_names, error_file_names, max_impl_repetition: int, 
):
    USER_PROMPT = f"""
Your task is to judge whether the approximation method was used effectively based on the debug logs by comparing the results with and without the approximation method.
If not, update the diff code to make the approximation method effective.

The permitted error threshold brought by the approximation method is 10% of the correlated energy value.
If the total calculation time with the approximation method is reduced compared to that without the approximation method, and the error is within the permitted threshold, you can consider that the approximation method was used effectively.
In addition, the approximation method will be regarded as effective only if a speedup of at least 2% is observed.

You must not change Davidson’s toleranceor conv_tol or conv_tol_normt or max_iter from their default values.

runtime logs(with debug and with approx. mode):
```
{(out_dir / log_file_names[0]).read_text()}
```

runtime logs(with debug and without approx. mode):
```
{(out_dir / log_file_names[1]).read_text()}
```

runtime errors(with debug and with approx. mode):
```
{(out_dir / error_file_names[0]).read_text()}
```

runtime errors(with debug and without approx. mode):
```
{(out_dir / error_file_names[1]).read_text()}
```

The current implementation code is as follows:
```
{impl_code}
```

approximation method:
```
{approximation_method}
```

{helper.DIFF_FORMAT_INSTRUCTION}

Describe diff code to make the approximation method effective in `updated_diff`.
If the approximation method was used effectively based on the debug logs, respond with `is_approximation_enough` as True.
You also need to provide an analysis in `analysis`.
    """
    user_prompt_file_name = "user_prompt.txt"
    Path(out_dir/user_prompt_file_name).write_text(USER_PROMPT)
    success_flag = False
    for i in range(max_impl_repetition):
        print(f"Implementation trial: {i + 1}/{max_impl_repetition}")
        st = time.time()
        result = Runner.run_sync(qc_approx_agent, input=USER_PROMPT)
        
        analysis_file_name = "approx_analysis.txt"
        impl_code_file_name = "implemented_code.py"
        updated_diff_file_name = "updated_diff_code.txt"
        updated_diff_code = result.final_output.updated_diff
    
        Path(out_dir / analysis_file_name).write_text(result.final_output.analysis)
        Path(out_dir / updated_diff_file_name).write_text(updated_diff_code)
        try:
            updated_impl_code = helper.apply_patch(
                original_code_str=impl_code,
                patch_str=updated_diff_code,
            )
            Path(out_dir / impl_code_file_name).write_text(updated_impl_code)
            success_flag = True
        except Exception as e:
            print("Error in applying patch:", e)
        et = time.time()
        print(f"⏱️ Time: {et - st:.2f} sec")
        if success_flag:
            break
    if success_flag:
        return result.final_output.is_approximation_enough, [user_prompt_file_name, impl_code_file_name, analysis_file_name, updated_diff_file_name]
    else:
        raise RuntimeError

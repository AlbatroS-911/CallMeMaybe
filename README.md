*This project has been created as part of the 42 curriculum by tokrabem.*
# Call Me Maybe
## Description

***Call Me Maybe***  is a function calling tool that translates natural language prompts into structured, machine-executable function calls. Given a prompt such as "What is the sum of 40 and 2?", the program does not answer the question directly: instead, it selects the appropriate function from a user-provided definition file (e.g. `fn_add_numbers`) and extracts its arguments with the correct types (`{"a": 40, "b": 2}`), writing the result to a JSON file. 

## Purpose
The goal is to achieve reliable structured output even with a small 0.6B-parameter model (Qwen/Qwen3-0.6B), which is normally unreliable at producing valid JSON when simply prompted. To guarantee this, the project implements constrained decoding from scratch: at each generation step, the logits produced by the model are modified so that only tokens keeping the output valid JSON and compliant with the function schemas can be selected. The function to call is chosen by the LLM itself, not by heuristics, and the program is built to handle malformed or missing input files gracefully.

## Instructions
All along the project, **uv** tool is used. **uv** is a packages manager using specific file (.toml) to install all the dependencies within our development environment coupled with a `Makefile` that wraps the usual setup, linting and execution steps.

### Installation
```bash
make install      # runs: uv sync
```
### Run

```bash
make run          # uses the default paths
```
or directly:

```bash
uv run python -m src [--functions_definition <file>] [--input <file>] [--output <file>]
```

| Option | Default |
|---|---|
| `--functions_definition` | `data/input/functions_definition.json` |
| `--input` | `data/input/function_calling_tests.json` |
| `--output` | `data/output/function_calling_results.json` |
| `--model` | `Qwen/Qwen3-0.6B` |

### Other Makefile rules

| Rule | What it does |
|---|---|
| `make debug` | runs the program with `pdb` |
| `make clean` | removes `__pycache__`, `.mypy_cache`, etc. |
| `make lint` | runs `flake8` and `mypy` |
| `make lint-strict` | runs `flake8` and `mypy --strict` |


By default, the program reads `data/input/functions_definition.json` and `data/input/function_calling_tests.json`, and 
writes the result into `data/output/function_calling_results.json`.

## Example usage
 
**`data/input/functions_definition.json`**
 
```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
    "returns": {"type": "number"}
  },
  {
    "name": "fn_greet",
    "description": "Generate a greeting message for a person by name.",
    "parameters": {"name": {"type": "string"}},
    "returns": {"type": "string"}
  }
]
```
 
**`data/input/function_calling_tests.json`**
 
```json
[
  {"prompt": "What is the sum of 2 and 3?"},
  {"prompt": "Greet shrek"}
]
```
 
**Command**
 
```bash
uv run python -m src
```
 
**`data/output/function_calling_results.json`**
 
```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  },
  {
    "prompt": "Greet shrek",
    "name": "fn_greet",
    "parameters": {"name": "shrek"}
  }
]
```
 
The program only *chooses* the function and its arguments. It never executes the function.

## Algorithm explanation
 
### How an LLM writes text
 
An LLM writes one **token** (a small piece of text) at a time:
 
1. The prompt is converted to token IDs (`encode`).
2. The model returns **logits**: one score for every token in its vocabulary.
3. One token is selected (usually the highest score) and added to the text.
4. Repeat.
### Constrained decoding
 
We intervene between steps 2 and 3. Before picking a token:
 
1. We work out which tokens are **allowed** at this exact point of the output.
2. We set the logits of all other tokens to `-inf`.
3. We pick the best remaining token.
A token with a score of `-inf` can never be chosen, so the output is valid by construction. We do not rely on the model "behaving".
 
### Token texts
 
The vocabulary file (`get_path_to_vocab_file()`) maps token strings to token IDs. Qwen uses byte-level BPE, so some characters are stored in a special form (for example `Ġ` means a leading space). We convert each token back to its real text, so we can check what it would add to the output. The vocabulary is loaded **once** at startup.
 
### Building the output step by step
 
The output is built in segments, following the function schema:
 
| Segment | How it is produced |
|---|---|
| `{"name": "` | forced text, no model call needed |
| function name | the **LLM chooses**, but only tokens that continue the name of an existing function are allowed |
| `", "parameters": {"` and each parameter name | forced text, taken from the schema |
| value of a `number` | only tokens that keep a valid number (`-`, digits, `.`) |
| value of a `string` | any token without `"`, `\` or a line break, plus the closing `"` |
| value of a `boolean` | only `true` or `false` |
| closing `}}` | forced text |
 
The function to call is always chosen by the LLM, never by keywords or rules.
 
## Design decisions
 
- **Schema-driven decoding.** The allowed tokens come from `functions_definition.json`, not from hard-coded function names. If the file changes, the program still works.
- **Forced text is not generated by the model.** When only one continuation is possible, we append it directly. This saves model calls and keeps the program fast.
- **Pydantic models** for all classes (functions, parameters, prompts), as required by the subject.
- **Clear errors.** Missing file, invalid JSON, wrong structure or model loading failure all give a readable message, never a crash with a traceback.
- **One bad prompt does not stop the run.** Each prompt is handled independently.
- **Standard library first.** Only `numpy`, `pydantic`, `json` and `argparse` are used in our code. `dspy`, `outlines`, `transformers`, `pytorch` and `huggingface` are **not** used directly (the provided `llm_sdk` uses them internally, which is allowed).
- Only **public** methods of `llm_sdk` are used.

## Performance analysis
 
> Fill in with your own measured numbers before the defense.
 
| Criterion | Target | Measured |
|---|---|---|
| Correct function and arguments | 90 %+ | `[X %]` on `[N]` prompts |
| Valid JSON | 100 % | `[X %]` |
| Total time for all prompts | under 5 min | `[X s]` on `[machine]` |


## Challenges faced
 
- **Not enough disk space.** The model download (about 1.5 GB) failed because the cache was in the home folder. Solved by moving `HF_HOME` and `UV_CACHE_DIR` to goinfre.
- **Loading the vocabulary.** The vocabulary is a flat JSON dictionary, not a nested structure, so a wrong key lookup caused an `int` object has no attribute `get` error.
- **Free text instead of JSON.** The first version only filtered *characters*, so ordinary English words (made of allowed letters) still passed. Solved by deciding the allowed tokens from the position in the JSON and the schema.
- **Never-ending generation.** The loop kept generating after the JSON was finished. Solved by stopping as soon as the output is complete (the end is deterministic with segment-based decoding).
- **Special token characters.** Tokens such as `Ġ` and `Ċ` do not match real text. Solved by converting token strings back to real text.
- **Nonsense prompts still give a valid call.** A meaningless string is a valid `string` argument, so the program still returns a function call. This is a known limit of the chosen scope.
## Testing strategy
 
Tests are kept in a `tests/` folder (not graded).
 
- **Input files:** missing file, empty file, invalid JSON, empty list, wrong structure (object instead of list), item without `prompt`.
- **Output:** output path with no folder, in a missing folder, or not writable.
- **Prompts:** empty, very long, quotes and apostrophes, accents, negative numbers, decimals, very large numbers, several numbers in one sentence.
- **Schemas:** function with no parameter, several parameters of mixed types, `boolean` type, only one function, function names that are prefixes of each other.
- **Ambiguous prompts:** greetings, gibberish, several plausible functions.
- **Validation of the result:** every output entry must contain exactly `prompt`, `name`, `parameters`; the name must exist; parameter names and types must match the schema.
- **Accuracy:** a small set of labelled prompts with the expected function and arguments, used to compute the success rate above.
- **Code quality:** `make lint` must pass (flake8 and mypy)
 
Notes:
 
- The JSON validity comes from the method itself (invalid tokens are impossible), not from luck.
- Speed depends mostly on the number of model calls. Forced segments cost nothing, so the model is only called when a real choice has to be made.
- Accuracy of the function choice depends on the model and on the quality of the function descriptions.


## Resources
https://qwen.readthedocs.io/en/stable/framework/function_call.html : official qwen site function calling documentation
https://zeroentropy.dev/concepts/constrained-decoding/ : mechanism of constraint decoding  
https://platform.openai.com/tokenizer : tokenizer visualisation using openAI model  
https://medium.com/@adimodi96/from-logits-to-tokens-9a36feab9cab : token, logits and how probability affect model generation
https://www.youtube.com/watch?v=QhgQKRRu3d4 : full explanation of json file generation thanks to a model (in french language)
https://www.markdownguide.org/basic-syntax/#bold : markdown documentation

## AI usage
It helped with:
- designing the architecture and the pipeline in order to generate the valid output.
- writing this README.
- explaining in easy way when some documentations were hard to understand.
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

## Algorithm explanation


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
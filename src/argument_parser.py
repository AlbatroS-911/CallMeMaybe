import argparse


def parse_args():
    parse = argparse.ArgumentParser(
        description="Translate natural language prompts into function call"
    )
    parse.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json",
        help="Input  for Json format"
    )
    parse.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json"
    )
    parse.add_argument(
        "--output",
        type=str,
        default="data/output/function_calling_results.json"
    )
    parse.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-0.6B"
    )

    return parse.parse_args()

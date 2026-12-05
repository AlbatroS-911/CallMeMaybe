"""Command-line options of the program."""
import argparse


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments of the program.

    Defines the options accepted by ``python -m src`` and reads them
    from ``sys.argv``. Every option is optional and has a default value.

    Options:
        --input: Path to the JSON file containing the prompts to process.
            Defaults to ``data/input/function_calling_tests.json``.
        --functions_definition: Path to the JSON file describing the
            available functions. Defaults to
            ``data/input/functions_definition.json``.
        --output: Path of the JSON file where the results are written.
            Defaults to ``data/output/function_calling_results.json``.
        --model: Name of the Hugging Face model to use.
            Defaults to ``Qwen/Qwen3-0.6B``.
        --verbose: Print the score of each candidate function.
            Disabled by default.

    Returns:
        argparse.Namespace: Object holding the parsed values, accessible
        as ``args.input``, ``args.functions_definition``, ``args.output``,
        ``args.model`` and ``args.verbose``.

    Raises:
        SystemExit: If an unknown option is given or if ``--help`` is
            requested (argparse prints the message and exits).
    """
    parse = argparse.ArgumentParser(
        description="Translate natural language prompts into function call"
    )
    parse.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json",
        help="JSON file containing the prompts to process"
    )
    parse.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json",
        help="JSON file describing the available functions"
    )
    parse.add_argument(
        "--output",
        type=str,
        default="data/output/function_calling_results.json",
        help="JSON file where the function calls are saved"
    )
    parse.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-0.6B",
        help="Hugging Face model name"
    )
    parse.add_argument(
        "--verbose",
        action="store_true",
        help="print the score of each candidate function"
    )

    return parse.parse_args()

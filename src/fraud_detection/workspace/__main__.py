"""Command line: `python -m fraud_detection.workspace validate | render | estimate | endpoint |
deployment`.

None of the commands signs in to Azure or changes anything there. `estimate` reads public list
prices over HTTPS. Output says that private values are set, never what they are.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from fraud_detection.workspace import costs
from fraud_detection.workspace.config import (
    DEFAULT_PRIVATE_PATH,
    DEFAULT_SETTINGS_PATH,
    REGION_RE,
    RENDER_DIR,
    ConfigError,
    PrivateConfig,
    RegionChoice,
    Settings,
    candidate_regions,
    check_target,
    choose_region,
    hosting_cores_needed,
    load_private,
    load_settings,
    training_cores_needed,
)
from fraud_detection.workspace.render import (
    DEFAULT_MODEL_PATH,
    fingerprint,
    read_model,
    render_deployment,
    render_endpoint,
    render_specs,
    write_specs,
)

STOP_MESSAGE = (
    "stop: no candidate region has the permitted capacity for the approved cluster."
    " Nothing was substituted; a GPU or another size needs separate approval (Decision #9)."
)
AUDIT_ITEM = "endpoint access beyond the approved callers is unchecked until #28 audits it"
# Printed until #99's job identities and storage layout are built; the build removes it.
STORAGE_ITEM = (
    "every job runs as one identity that can read all of storage, test and the raw file included;"
    " no job runs on real data until #18 builds and checks #99's job identities"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fraud_detection.workspace",
        description="Check, render and price the Azure ML workspace configuration (#17), and"
        " render the scoring endpoint (#27) and its deployment (#81). Nothing here signs in to"
        " Azure or changes it.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--settings",
        type=Path,
        default=DEFAULT_SETTINGS_PATH,
        help=f"committed settings (default {DEFAULT_SETTINGS_PATH})",
    )
    common.add_argument(
        "--private",
        type=Path,
        default=DEFAULT_PRIVATE_PATH,
        help=f"private, Git-ignored settings (default {DEFAULT_PRIVATE_PATH})",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "validate", parents=[common], help="check both files and report the region choice"
    )
    render = commands.add_parser(
        "render", parents=[common], help="write the spec files for the chosen region"
    )
    render.add_argument(
        "--out",
        type=Path,
        default=RENDER_DIR,
        help=f"Git-ignored output folder (default {RENDER_DIR})",
    )
    estimate = commands.add_parser(
        "estimate", parents=[common], help="price the plan with public list prices"
    )
    estimate.add_argument("--region", help="price another region; needs --what-if")
    estimate.add_argument(
        "--what-if",
        action="store_true",
        help="allow a region other than the chosen one, labelled as a what-if",
    )
    endpoint = commands.add_parser(
        "endpoint",
        parents=[common],
        help="write the scoring endpoint spec, its score-only role and the callers' grants",
    )
    endpoint.add_argument(
        "--out",
        type=Path,
        default=RENDER_DIR,
        help=f"Git-ignored output folder (default {RENDER_DIR})",
    )
    deployment = commands.add_parser(
        "deployment",
        parents=[common],
        help="write the online deployment that serves one registered model version",
    )
    deployment.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Git-ignored output of az ml model show (default {DEFAULT_MODEL_PATH})",
    )
    deployment.add_argument(
        "--out",
        type=Path,
        default=RENDER_DIR,
        help=f"Git-ignored output folder inside this checkout (default {RENDER_DIR})",
    )
    return parser


def _load(args: argparse.Namespace) -> tuple[Settings, PrivateConfig, RegionChoice]:
    settings = load_settings(args.settings)
    private = load_private(args.private, settings)
    return settings, private, choose_region(settings, private)


def _validate(args: argparse.Namespace) -> int:
    settings, private, choice = _load(args)
    compute = settings.compute
    hosting = settings.hosting
    print(f"settings: ok ({args.settings})")
    print("private file: ok; subscription_id, resource_group and workspace_name are set")
    print(
        f"cluster {compute.name}: {compute.min_instances} to {compute.max_instances}"
        f" x {compute.size}, needs {training_cores_needed(settings)} cores of"
        f" {compute.quota_family} and of the regional total"
    )
    print(
        f"hosting: {hosting.instance_count} x {hosting.instance_type}, needs"
        f" {hosting_cores_needed(settings)} cores of {hosting.quota_family}"
        " with the upgrade reserve"
    )
    callers = len(private.approved_callers)
    named = "is set" if private.endpoint_name is not None else "is not set"
    print(
        f"endpoint: auth_mode {hosting.auth_mode}; endpoint_name {named};"
        f" {callers} approved caller(s)"
    )
    for item in _endpoint_items(private):
        print(f"open item: {item}")
    print(f"open item: {STORAGE_ITEM}")
    for region in candidate_regions(settings, private):
        print(f"checks target for {region}: {check_target(settings, private, region)}")
    for note in choice.notes:
        print(f"  {note}")
    if choice.status == "pending":
        print("region: pending; record the read-only checks, then run validate again")
        return 0
    if choice.status == "stop":
        print(STOP_MESSAGE)
        return 1
    print(f"region: {choice.region} (fingerprint {fingerprint(settings, private, choice.region)})")
    for item in choice.open_items:
        print(f"open item: {item}")
    return 0


def _render(args: argparse.Namespace) -> int:
    settings, private, choice = _load(args)
    if choice.status == "stop":
        raise ConfigError([STOP_MESSAGE])
    specs = render_specs(settings, private, choice)
    paths = write_specs(specs, args.out)
    names = ", ".join(path.name for path in paths)
    print(f"rendered {names} for {choice.region} in {args.out}")
    print("Apply them in #18 only after approval; see the README.")
    for item in choice.open_items:
        print(f"open item: {item}")
    print(f"open item: {STORAGE_ITEM}")
    return 0


def _endpoint_items(private: PrivateConfig) -> list[str]:
    items = []
    if private.endpoint_name is None or not private.approved_callers:
        items.append(
            "the endpoint command needs endpoint_name and [[approved_callers]] in the private file"
        )
    items.append(AUDIT_ITEM)
    return items


def _endpoint(args: argparse.Namespace) -> int:
    settings = load_settings(args.settings)
    private = load_private(args.private, settings)
    paths = write_specs(render_endpoint(settings, private), args.out)
    names = ", ".join(path.name for path in paths)
    print(f"rendered {names} for {len(private.approved_callers)} approved caller(s) in {args.out}")
    print("Apply them in #28 only after its access audit; see the README.")
    print(f"open item: {AUDIT_ITEM}")
    return 0


def _deployment(args: argparse.Namespace) -> int:
    # Imported here: the driver loads PyTorch, which the other commands don't need.
    from fraud_detection.pipelines import driver

    settings = load_settings(args.settings)
    private = load_private(args.private, settings)
    model = read_model(args.model)
    try:
        commit = driver.clean_commit()
    except driver.DriverRefused as error:
        raise ConfigError([str(error)]) from None
    paths = write_specs(render_deployment(settings, private, model, args.out, commit), args.out)
    names = ", ".join(path.name for path in paths)
    print(
        f"rendered {names} for model {model.name} version {model.version}"
        f" (deployment fraud-v{model.version}, commit {commit[:12]}) in {args.out}"
    )
    print(
        "Create it in #28 from this checkout, right after rendering; the README gives the order"
        " and the checks."
    )
    return 0


def _estimate(args: argparse.Namespace, fetch: costs.FetchJson) -> int:
    settings, private, choice = _load(args)
    if args.what_if and args.region is None:
        raise ConfigError(["--what-if needs --region"])
    if args.region is None:
        if choice.status != "chosen" or choice.region is None:
            raise ConfigError(
                [
                    "estimate needs a chosen region; finish the checks, or price a region"
                    " with --region and --what-if"
                ]
            )
        region = choice.region
    else:
        if not REGION_RE.fullmatch(args.region):
            raise ConfigError(["--region must be an Azure region name such as eastus2"])
        if args.region != choice.region and not args.what_if:
            raise ConfigError(["--region is not the chosen region; add --what-if to price it"])
        region = args.region
    estimate = costs.build_estimate(settings, region, fetch)
    stamp = fingerprint(settings, private, region)
    print(costs.format_estimate(estimate, fingerprint=stamp, what_if=region != choice.region))
    return 0


def main(argv: Sequence[str] | None = None, fetch_json: costs.FetchJson | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate":
            return _validate(args)
        if args.command == "render":
            return _render(args)
        if args.command == "endpoint":
            return _endpoint(args)
        if args.command == "deployment":
            return _deployment(args)
        return _estimate(args, fetch_json or costs.fetch_json)
    except ConfigError as error:
        for problem in error.problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1
    except costs.PriceError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        # Details could quote a private value, so only the kind of failure is shown.
        print(f"error: unexpected {type(error).__name__}; details are hidden", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

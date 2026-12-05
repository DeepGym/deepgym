"""Build the E2B template that CLI agent sessions boot: Node, Python, the sqlite3 CLI,
util-linux, and both CLIs at the releases DeepGym tests (``cli_install_command()``).

    python scripts/build_e2b_cli_template.py NAME

Needs the ``e2b`` extra and E2B_API_KEY. Prints the template's id, build id and name; give
the name as an environment's ``image``, or as DEEPGYM_CLI_TEMPLATE to the live CLI smoke
(see docs/agent-harnesses.md). Name each build anew, for example with its date, so that a
recording made on the old one still names what it ran on.
"""

from __future__ import annotations

import sys

from e2b import Template, TemplateClass

from deepgym.agents import cli_install_command


def cli_template() -> TemplateClass:
    """The template's build steps; nothing is built until :func:`main` asks E2B to."""
    return (
        Template()
        .from_node_image('22')
        .apt_install(
            ['python3', 'sqlite3', 'util-linux', 'sudo', 'git', 'procps', 'ca-certificates']
        )
        # The Node image links yarn on root's PATH into /opt, owned by another user id: a
        # session refuses a PATH that anyone but root can change, and nothing here needs yarn.
        .run_cmd(
            'rm -f /usr/local/bin/yarn /usr/local/bin/yarnpkg && rm -rf /opt/yarn-v*', user='root'
        )
        .run_cmd(cli_install_command(), user='root')
        # The build fails unless each one is there: `command -v` given several names can
        # pass with some of them missing.
        .run_cmd(
            'claude --version && codex --version && python3 --version && sqlite3 --version && '
            'for tool in setpriv nsenter unshare useradd timeout node curl; '
            'do command -v "$tool" || exit 1; done',
            user='root',
        )
    )


def main(name: str) -> None:
    """Build the template on E2B under *name* and print what E2B made."""
    info = Template.build(
        cli_template(),
        name,
        cpu_count=2,
        memory_mb=4096,
        on_build_logs=lambda entry: print('build:', entry, flush=True),
    )
    print('built:', info.name, 'template', info.template_id, 'build', info.build_id)


if __name__ == '__main__':
    main(sys.argv[1])

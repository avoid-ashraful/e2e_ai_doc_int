"""`python -m docintel.web <command>`: the manage.py equivalent for standard Django commands."""

import os
import sys


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "docintel.web.settings")
    from django.core.management import execute_from_command_line

    execute_from_command_line(["python -m docintel.web", *sys.argv[1:]])


if __name__ == "__main__":
    main()

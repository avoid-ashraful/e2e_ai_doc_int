"""Django admin + answer screens: a read view over the pipeline's SQLite store.

The settings module is `docintel.web.settings`; start with `docintel web serve` or
`python -m docintel.web runserver --noreload`. The pipeline tables are never modelled with the
Django ORM: views read them through `docintel.db.connect()`, one connection per request.
"""

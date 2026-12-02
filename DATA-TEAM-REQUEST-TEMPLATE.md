# Template: asking a data team for catalog snapshots

A message to send to whoever administers the Snowflake database (and, if it applies, the
Postgres database it is loaded from), asking them to take a catalog snapshot with
`catalog_reader.py`. They follow [`SNOWFLAKE-SNAPSHOT.md`](SNOWFLAKE-SNAPSHOT.md); what
comes back is imported with `ontokit sql import` (see [`ONTOKIT.md`](ONTOKIT.md)).

Before sending:

- Fill in the bracketed parts: `[NAME]`, `[DATABASE]`, `[SCHEMAS]`, `[POSTGRES DATABASE]`,
  `[YOUR NAME]`.
- Name the schemas you care about. The guide tells them to always pass `--schema`, so do
  not ask for the whole database.
- Change `--schema public` if the Postgres tables live in another schema.
- Drop the section "The Postgres source too" if there is no such database, or if you will
  take that snapshot yourself. Then also trim the subject to "a catalog snapshot", "each
  snapshot file" to "the snapshot file", and the Postgres half of the privileges line.
- Keep the two points under "Two things you should know first" accurate. The first one
  stops being true once the script has run against a live Snowflake account; update it
  then, here and in the guide.

```text
Subject: Request: catalog snapshots of [DATABASE] (metadata only, about 15 minutes)

Hi [NAME],

I'm building a map of the business concepts in [DATABASE] and how they relate, so that people and tools can find and join the right tables. To start it I need a catalog snapshot, and I'd like to ask you to take one.

What I'm asking for
A single JSON file with the names of tables and columns, their types, their declared keys and their comments, for these schemas: [SCHEMAS]. It contains no row data. Nothing selects from a table.

How
I wrote a small script for this. It is one Python file that uses only the standard library, plus Snowflake's own Python connector. The guide has the steps and lists every SQL statement the script sends:

https://github.com/jswhitworth/nlp-research/blob/main/SNOWFLAKE-SNAPSHOT.md

Before anything connects, you can print the exact statements for your settings with --dry-run. That step needs no install.

The Postgres source too
If you also look after the Postgres database this data is loaded from, [POSTGRES DATABASE], I'd like the same snapshot of it. Postgres enforces its foreign keys, so I can carry those relationships over to the Snowflake tables. The same script reads it, using the standard PG* environment variables or ~/.pgpass, in a read-only session:

  python3 catalog_reader.py --engine postgres --schema public --dry-run
  uv run --no-project --with "psycopg[binary]==3.3.9" catalog_reader.py --engine postgres --schema public -o source.json

If someone else owns that database, tell me who and I'll ask them.

Two things you should know first
1. The script has been tested on PostgreSQL and DuckDB, but not yet against a live Snowflake account. Yours would be the first Snowflake run, so please treat it as a trial. If something fails or looks wrong, that is useful to me, and the output is all I need.
2. The script is about 700 lines and meant to be read before it is run. If you would rather not run it, the statements in the guide are plain SQL, and I'm glad to work out another way with you.

What I need back
- each snapshot file, after you have reviewed it (the guide shows how to check the comments it captured);
- the terminal output, including any notes it prints.

Two questions that would help a lot
- Are foreign keys declared in the Snowflake schemas, or are the relationships documented somewhere else (a modelling tool, dbt tests)?
- Where keys are declared, can they be relied on? Snowflake does not enforce them on standard tables.

Snowflake needs a role that can see the tables and any small warehouse. Postgres needs a role that can connect. No other privileges.

Thanks, and tell me if a different approach would suit you better.

[YOUR NAME]
```

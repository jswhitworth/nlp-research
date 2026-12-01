# Taking a catalog snapshot of a Snowflake database

This guide is for a Snowflake administrator who has been asked to run this tool and has
not seen the project before. It takes about fifteen minutes. The result is one JSON file,
which you review and send back to the person who asked.

## What you are being asked for

A **catalog snapshot**: the names of tables and columns, their types, their declared keys
and their comments, for the schemas you choose. The person who asked will turn it into a
map of the business concepts in the database and how they relate.

**Read this first.** This is a small research tool, not a product.

- It has been tested on DuckDB and PostgreSQL. **It has not yet been run against a live
  Snowflake account.** Yours is the first run, so treat it as a trial and report anything
  odd.
- It only reads. Every statement it sends is listed below, and `--dry-run` prints them
  for your exact settings before anything connects.
- If you would rather not install anything, you can stop after the dry run and tell the
  requester. The statements are plain SQL and can be reviewed on their own.

## What it reads, and what it does not

It sends seven statements, or eight if you do not name the database. None of them selects
from a table, so no row data leaves Snowflake.

For `--database ANALYTICS --schema PUBLIC` the statements are exactly these:

```sql
SELECT table_catalog, table_schema, table_name, table_type, comment FROM ANALYTICS.INFORMATION_SCHEMA.TABLES WHERE table_schema IN ('PUBLIC');
SELECT table_schema, table_name, column_name, ordinal_position, data_type, is_nullable, comment FROM ANALYTICS.INFORMATION_SCHEMA.COLUMNS WHERE table_schema IN ('PUBLIC');
SELECT constraint_schema, constraint_name, table_schema, table_name, constraint_type, enforced, rely FROM ANALYTICS.INFORMATION_SCHEMA.TABLE_CONSTRAINTS WHERE constraint_schema IN ('PUBLIC');
SHOW PRIMARY KEYS IN SCHEMA ANALYTICS."PUBLIC";
SHOW UNIQUE KEYS IN SCHEMA ANALYTICS."PUBLIC";
SHOW IMPORTED KEYS IN SCHEMA ANALYTICS."PUBLIC";
SELECT constraint_schema, constraint_name, unique_constraint_schema, unique_constraint_name FROM ANALYTICS.INFORMATION_SCHEMA.REFERENTIAL_CONSTRAINTS WHERE constraint_schema IN ('PUBLIC');
```

The last one runs only if `SHOW IMPORTED KEYS` fails. Without `--database`, a
`SELECT CURRENT_DATABASE()` comes first.

| The snapshot contains | It never contains |
|---|---|
| Database, schema, table, view and column names | Any row of any table |
| Column data types and nullability | Row counts, sizes or statistics |
| Primary, unique and foreign keys, and whether each is enforced | View definitions or other SQL text |
| Table and column **comments** | Users, roles, grants or query history |

Comments are free text written by your colleagues, so they are the one place something
sensitive could appear. Step 5 shows how to check them.

## What you need

- **A role that can see the tables to include.** The tool never selects from a table, so
  visibility is all it needs. Snowflake returns "only objects for which the current role
  has been granted access privileges", so anything the role cannot see is left out
  without an error. An existing read-only role is the natural choice.
- **A warehouse.** Snowflake requires a running warehouse for `INFORMATION_SCHEMA`
  queries. The smallest size is enough. The `SHOW` commands need none.
- **On your machine:** `git`, and [`uv`](https://docs.astral.sh/uv/) (a Python package
  manager; `brew install uv` on macOS). `uv` fetches Python 3.11 or 3.12 itself if you
  lack it. The tool has only been run on macOS.

## Steps

### 1. Get the tool

```bash
git clone https://github.com/jswhitworth/nlp-research.git
cd nlp-research
uv sync --extra snowflake
```

This installs about 80 Python packages, including Snowflake's own
`snowflake-connector-python` 5.2.0, into a `.venv` folder inside `nlp-research`. Nothing
is installed outside that folder. The repository holds more than this tool; you only need
the one command below.

### 2. See what it will send

```bash
uv run ontokit sql snapshot --engine snowflake --database ANALYTICS --schema PUBLIC --dry-run
```

Use your own database and schema names. This connects to nothing and prints the
statements. They should match the list above with your names in place.

- Give schema names in their **exact stored case**, usually upper case. Repeat `--schema`
  for several schemas.
- **Always pass `--schema`.** Snowflake rejects `INFORMATION_SCHEMA` queries that are not
  selective enough, and the modelled schemas (marts, core) are the useful ones anyway.

### 3. Define a connection

The tool takes no credentials. It uses a named connection from the Snowflake Python
connector's own `connections.toml`, which is `~/.snowflake/connections.toml` if a
`~/.snowflake` folder exists. If you use the Snowflake CLI you may already have one.

```toml
[catalog_read]
account = "myorg-myaccount"
user = "jdoe"
authenticator = "externalbrowser"   # browser single sign-on; use what your account requires
role = "ANALYST_READ"
warehouse = "COMPUTE_XS"
database = "ANALYTICS"
```

Snowflake's documentation says a connection definition accepts the same options as the
connector's `connect()` function, so password or key-pair settings go in the same place.

### 4. Take the snapshot

```bash
uv run ontokit sql snapshot --engine snowflake --connection catalog_read \
    --database ANALYTICS --schema PUBLIC -o data/ontokit/snapshots/analytics.json
```

It prints one summary line and then any notes:

```
data/ontokit/snapshots/analytics.json: snowflake ANALYTICS: 212 tables (40 with a primary key), 18 views, 12 foreign keys (0 enforced)  [3f9a1c2b7d10]
  note: ...
```

- **"0 enforced" is normal.** Snowflake does not enforce primary, unique or foreign keys
  on standard tables. Only hybrid tables show as enforced.
- **Check the counts against what you know.** If the database has declared keys and the
  line shows none, something went wrong; send the output anyway.
- **Notes say what could not be read.** See "If something goes wrong".

### 5. Review the file

It is indented JSON, one entry per table. To read every comment it captured:

```bash
grep -n '"comment": "' data/ontokit/snapshots/analytics.json
```

If a table or comment should not be shared, delete that table's entry from the file, or
re-run with a narrower `--schema` list. The file is meant to be edited and reviewed.

### 6. Send it back

Send the requester two things, by whatever channel you would use for schema
documentation:

1. the snapshot file;
2. the terminal output of step 4, including any notes.

Do not commit the file. The repository is public; `data/` is ignored by git so that a
snapshot saved there cannot be committed by accident.

To remove everything afterwards, delete the `nlp-research` folder.

## If something goes wrong

| You see | What it means |
|---|---|
| `could not open the connection named ...` | The name is not in `connections.toml`, or the file is somewhere the connector does not look. The message includes the connector's own error. |
| An error about the permissions of `connections.toml` | The connector may refuse a file others can read. `chmod 600` it. |
| `Information schema query returned too much data` | Snowflake's own limit. Pass fewer schemas per run and take several snapshots. |
| An error mentioning a warehouse | No warehouse is set or running for the session. Add `warehouse` to the connection. |
| `no tables found in schema(s) [...]` | The schema name's case does not match, or the role cannot see it. |
| `note: SHOW IMPORTED KEYS failed` or `SHOW UNIQUE KEYS failed` | These two commands are not in Snowflake's documentation. The tool falls back to recording which table references which, without the column names. The snapshot is still usable; send it with the note. |
| `note: ... returned 10000 rows` | The key list may have been cut short. Take one schema per run. |
| Fewer tables than expected, no error | The role cannot see them. |
| Anything else | Send the full output to the requester. A failed first run is useful information. |

## What happens to the file

The requester runs a second command on their own machine, which needs no database
access:

```bash
uv run ontokit sql import analytics.json
```

It turns tables into entities, columns into attributes and foreign keys into named
relations, and reports what it could not use. Two things decide how useful the result is,
and you are the person who knows them:

- **How many keys are declared.** Relations come only from declared foreign keys. A
  warehouse with few of them gives a list of tables and columns with little to connect
  them. If the relationships are documented elsewhere (a modelling tool, dbt tests), say
  so.
- **Whether the declared keys are true.** On standard tables Snowflake does not check
  them, so the tool records each one as a claim. If you know which can be relied on,
  that is worth a sentence in your reply.

## For the requester: using what comes back

```bash
uv run ontokit sql import data/ontokit/snapshots/analytics.json          # build the graph; prints the report
uv run ontokit sql import data/ontokit/snapshots/analytics.json --json   # the same report as JSON
uv run ontokit concepts list -g sql-snowflake-analytics -q customer      # find concepts
uv run ontokit concepts show snowflake:ANALYTICS.PUBLIC.ORDERS -g sql-snowflake-analytics
uv run ontokit export jsonld -g sql-snowflake-analytics -o analytics.jsonld   # for other tools
```

The import report lists join tables read as relations, possible subtypes, foreign keys
that point outside the snapshot, and tables with no keys at all. `ONTOKIT.md` explains
each rule and its limits.

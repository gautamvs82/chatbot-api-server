-- Run by the observability-setup service of compose.yaml, after the API has made the observability views. Safe to
-- run again. Gives Grafana a database user that can read the aggregated views and nothing else, so a dashboard
-- (or anyone who can edit one) can't read conversations or password hashes.
-- psql sets :gpw to the password.
SELECT format('CREATE ROLE grafana_ro LOGIN') WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'grafana_ro')
\gexec
ALTER ROLE grafana_ro PASSWORD :'gpw';
-- Read-only, whatever else is granted by mistake later
ALTER ROLE grafana_ro SET default_transaction_read_only = on;
ALTER ROLE grafana_ro SET statement_timeout = '15s';

REVOKE ALL ON SCHEMA public FROM grafana_ro;
GRANT USAGE ON SCHEMA observability TO grafana_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA observability TO grafana_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA observability GRANT SELECT ON TABLES TO grafana_ro;

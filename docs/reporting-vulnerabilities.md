# Security policy

## Supported versions

MuxRT is pre-1.0. Only the latest commit on the default branch and the most recent release
receive fixes.

## Trust model

MuxRT executes native workers and device plugins with the privileges of the host user. Treat catalogs, release indexes and all executable paths as trusted inputs. Verify checksums before installation. Install offline importers only in a separate build prefix. Restrict access to the service socket to authorized users.

## Reporting a vulnerability

Report privately through GitHub: open the repository's **Security** tab and choose
**Report a vulnerability**. Include the affected commit or release, the steps to reproduce
and the impact you observed. Please allow 14 days for a first response before disclosing.

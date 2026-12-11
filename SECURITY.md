# Security policy

## Supported versions

MuxRT is pre-1.0. Only the latest commit on the default branch and the most recent release
receive fixes.

## Trust model

MuxRT runs model code. Treat every model package, catalog adapter, HTTP protocol adapter,
device plugin and release index as executable code with the privileges of the user who
starts `muxrt`:

- A model package's Python or native worker is imported or executed when its plan loads.
- `--catalog-adapter`, `MUXRT_CATALOG_ADAPTERS`, `--adapter` on the HTTP gateway and
  `MUXRT_DEVICE_PLUGINS` load code from the paths you give.
- A release index points at packages that will run once installed.

Load these only from sources you trust, and check published checksums before you install a
release. The Unix socket and the HTTP gateway have no authentication; the gateway binds only
`127.0.0.1`. Do not expose either to an untrusted network, for example through a proxy.

## Reporting a vulnerability

Report privately through GitHub: open the repository's **Security** tab and choose
**Report a vulnerability**. Include the affected commit or release, the steps to reproduce
and the impact you observed. Please allow 14 days for a first response before disclosing.

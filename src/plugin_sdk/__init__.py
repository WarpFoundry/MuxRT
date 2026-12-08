"""The only host surface a MuxRT plugin may import.

Plugins live outside the platform and must not reach into ``runtime``: everything they need
from the host is re-exported here, grouped by concern. A name leaves this package only with a
new ``ABI``; adding a name keeps the ABI.

``ABI`` matches the plugin ABI the Rust host checks when it loads a native plugin.
"""

ABI = 1

# Pruned INT8 service replay

The three replays produced identical generation and top-128 outputs through the service. The first request in current.json began with an empty installation cache and took 21.45 seconds. The next two processes reused the installed files and took 7.58 and 5.29 seconds for their first requests. Warm chat medians were 317.30, 318.71 and 320.20 ms. The archived clean reference reports 323.34 ms. Distribution requests took 163.20, 145.03 and 118.44 ms. These single distribution samples vary across restarts. [Original measurements](reference.json)

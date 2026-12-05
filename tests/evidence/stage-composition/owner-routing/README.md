# Routing an owned session at a scheduling boundary

A bound session or parked checkpoint already identifies its only eligible plan. The dispatcher checks that plan against the same live device, route and recovery conditions. For an empty request queue it processes pending model starts and stops directly. The fixed grants and model packages are unchanged in this comparison.

The dispatcher probe used 16 resident fixed-grant plans. Each executable ran four starts in alternating order on CPU 3, with 1,000 warmups and 100,000 measured operations per start. A poll while the active worker held the request decreased from 819 to 487 ns. An empty request queue decreased from 347 to 34 ns. These times exclude model execution.

The second probe went through the public Unix service and a no-op Python model. Each of two starts per arm served 64 timed requests of 28 steps on CPUs 8–11. With 16 catalog plans, one loaded, the median inter-step interval decreased from 14.535 to 13.752 µs. With one plan it measured 13.650 and 13.737 µs. The service probe uses synthetic unrequested catalog entries, while the dispatcher probe holds all 16 resident grants.

[Measurements and binary hashes](cpu.json) · [Individual starts](cpu-trials.json.gz)

A separate real CUDA replay timed out a worker while a delayed reply still existed. Its replacement reused the same plan and request ID. The retired pipe was closed, the new worker returned 14 and then 18, and the final stop released the grant. Both worker identities and their confirmed stage bindings are recorded. [Replacement and grant receipt](replacement.json)

A separate replay measures fresh requests against catalogs of 1, 128 and 512 plans and checks independent language, speech, vision and device workloads. [Catalog selection and execution times](catalog-selectors/README.md)

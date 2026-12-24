# Build log: what went wrong and how it was fixed

Newest at the bottom. "Smoke run" means `make smoke`, the small version of the pipeline.

## 1. The laptop is smaller than it looks

- **Found:** WSL2 is capped at 10 GB of memory and 4 CPU cores, shared by Kafka, Spark, Redis, the scorer and the generator.
- **Done:** every container has a memory limit. Offline jobs run before Kafka starts, so they never compete. Models train on the CPU inside Docker, because a network this small does not need the GPU.

## 2. The event rate sagged during the live run

- **Seen:** in the first smoke run the generator fell from 471 to 419 events per second, with a target of 500. The monitor raised 11 throughput alerts, so it did its job.
- **Cause:** a bug in the simulator. When it picked a user who already had an open session, that new session was lost. The busier the world, the more it lost.
- **Fix:** draw again until the right number of sessions has started. Added a regression test, `test_live_rate_does_not_sag`.

## 3. The drift check cried wolf

- **Seen:** 17 of 17 features raised a drift alert in the smoke run.
- **Cause:** a few live minutes were compared with several days of training data. A short slice always looks different from several days, even on a normal day.
- **Fix:** the same check now also runs on 24 equally short slices of ordinary history. An alert needs a PSI above 0.2 and above everything seen in those slices.

## 4. Training assumed older features than serving delivers

- **Seen:** training used features as they were 10 seconds before each ad view. The measured lag was 4.2 seconds (median).
- **Fix:** the assumed lag is now 5 seconds.

## 5. Live scoring requests came in bursts

- **Seen:** the live scoring client showed 28 ms median latency, the load test 2 ms.
- **Cause:** the client sent a whole second of requests at once, so they queued behind each other.
- **Fix:** requests are now spread evenly.

## 6. `kind` and `kind.exe` collided

- **Seen:** in Git Bash, saving the Linux file `kind` overwrote the Windows file `kind.exe`.
- **Fix:** each platform gets its own file name in `.bin/`.

## 7. The first full run failed at the very last step

- **Seen:** all stages worked, but writing the README stopped with `KeyError: 'deep_minus_logreg_auc'`.
- **Cause:** I edited the training script while the run was going. The README asked for a number the running version did not save.
- **Fix:** the committed results come from a new, complete run with no edits in between.

## 8. Kubernetes could not load the Redis and Kafka images

- **Seen:** `kind load docker-image` failed with `content digest ... not found`, and the scorer never started.
- **Cause:** these public images cover several processor types, but Docker had only downloaded one. `kind` tried to copy all of them.
- **Fix:** only the locally built image is copied in. The cluster downloads the public ones itself.

## 9. Two humps in the response times

- **Seen:** with 16 clients, some requests took about 3 ms and others about 20 ms.
- **Cause:** connections are not shared evenly between the two scorer workers. The load test now records which worker answered. In the final run, one worker did all the work with 4 and 16 clients, and 16 clients got only 574 requests per second. In the run before, 16 clients reached 1,178.
- **Fixed later:** see entry 11.

## 10. The claim checker rejected my own sentence

- **Seen:** in the final run, `verify_claims.py` failed on "the time of day gain is within the noise".
- **Cause:** I wrote that after the first full run (+0.0006 AUC). The final run measured +0.0011, which is small but larger than the spread between repeat runs.
- **Fix:** corrected the README text and its check. All stages of the final run had finished, so the results files are unchanged. Only the README step was run again.

## 11. A load balancer for the scorers

Short tests with only Redis and the scorer running, 6 seconds per step, requests per second:

| Clients | Two workers, shared port | nginx, two scorers |
|---|---|---|
| 1 | 545 | 437 |
| 4 | 797 | 1,397 |
| 16 | 829 | 1,687 |
| 64 | 1,644 | 1,681 |

- **Cause of the old problem:** open connections stay with one worker. nginx shares out each request instead.
- **Cost:** one extra network stop, so a single client gets slightly slower answers.
- **Tried and dropped:** the faster `hiredis` parser. It saved about 0.05 ms per lookup, but the full request was no faster.
- **My first nginx config had a flaw:** it looked up the scorers only when it started, so a replaced scorer would have been missed. It now keeps looking.
- **A bad test, then a good one:** my first crash test killed the scorer after the load had ended, so it proved nothing. The crash test is now a stage of the full run (`scripts/failover.sh`).
- **Seen once, not explained:** when both scorers were down at the same time, requests failed until they were back. After that, one of the two got no traffic for at least 15 seconds. It was sharing the load again in the next test, under a minute later.

Full run with the live stream going, before and after: 16 clients went from 574 to 1,094 requests per second and 4 clients from 642 to 906. 64 clients stayed level (1,126 and 1,119). One client got slower (451 to 314). Killing a scorer caused no failed requests.

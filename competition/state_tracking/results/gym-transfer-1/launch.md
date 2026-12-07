# GYM-TRANSFER-1 collection record

Submitted December 7 at 16:44 UTC as MIT Engaging job 32097072 from
`a03d85e464e214ef3466ec88c58b272d172df1f6`. The [amendment](design.md)
allowed this platform before collection. The remaining Modal grant and expiry
could not be verified. There is no parallel Modal job.

The [worker](mit.sh) requests one H200 on the interruptible partition, four
CPUs, 96 GiB host memory and at most 8 hours 20 minutes, including startup.
The collector stops after 29,000 seconds at most, reserving the last 120 for
partial records. The [bundle](mit-bundle.sha256) pins the original checkpoint,
the only prompts and the code staged for this job. The worker mounts the public
Inkling release and original checkpoint read-only. Neither training rows nor
transfer answers are staged.

The Halo Hopper 1.3.0 Apptainer file has SHA-256
`e74e66fabe3a6d8ee257dddf48d349cc995fbb6fe106e008316982a1231b1f92`.
The [asset list](../mit-rehearse-1/expected-assets.json) includes the OCI
manifest and all release file digests. A [six-item comparison](../mit-rehearse-1/README.md)
with identical model weights found identical generated text on MIT and Modal.
It cannot guarantee equivalence across other prompts.

Submission does not establish completion. Keep the key sealed until the
[archive audit](collection.md) verifies both complete sets of replies and the
raw archive has been pushed. No replacement requests or second launch.

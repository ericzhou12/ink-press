# MIT cluster attempts

The first CPU staging job, 31519771 on December 3, ran for three seconds on four allocated CPUs. It exited with status 127 because the compute node could not find `skopeo` in the path that worked on the login node. Slurm cancelled dependent H200 job 31519774 before allocating a GPU. No model replies were generated.

The corrected staging script checks the public OCI manifest bytes directly against the same frozen SHA-256. The CPU and GPU scripts select MIT's shared Apptainer 1.4.2 installation by absolute path. The original scripts are preserved at commit `b1492e0a`. The model revision, question bytes, decoding, grader, job sizes and time limits remain those registered for the first attempt.

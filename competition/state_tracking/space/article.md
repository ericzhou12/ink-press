#  The Ink Press: Token optimization through task state compression

Team lead: @ericzhou12. Team: @ericzhou12 and @rexziywbang. Track: ft-inkling

### Introduction:

As model capabilities increase, tasks are less and less bottlenecked on ability but rather on token and time spend while working through problems [6][7][8]. Harder tasks require long reasoning traces containing many problem states and oftentimes have to break into subtasks which split into states of their own. When written out in reasoning traces, this state tracking behavior becomes a significant portion of resource spend which heavily slows down problem solving. In our bin tasks that we trained our model on, we found that 75% of characters in the base model's reasoning comprised of state-tracking behavior.

In this research, we post-trained Thinking Machine's Inkling 2 Mini [1] using White Circle Halo's offline GRPO [2][14] on simple state tracking problems [3][4], rewarding it on accuracy and token spend. The goal was to have the model learn to hold state silently or in compacted forms in ways that generalize across all tasks because nearly every important long-running task in any industry or field requires some type of state tracking. We chose Inkling 2 Mini for this study with the intuition that the looped architecture may allow the model to hold and pass richer state information internally across the full probability distribution in the looped transformers.

We find that this reinforcement learning on simple state-tracking problems does generalize extremely well and is able to cut token spend on all tested benchmarks, including in math, coding, science, and general tasks. It is also incredibly effective at these minimizations with little to no effect on accuracy, even slightly improving on some benchmarks. On average across state-tracking specific tests that we ran, token spend per task was decreased by ~41% and time spent by ~35%. Across benchmarks in other areas, token spend per task decreased by ~23%.
### Post-training:

For our reinforcement learning data we used a simple bin state-tracking setup; we also wrote a generator script to split and seed questions for this. The questions present four bins with twelve possible state updates (i.e. add, swap, remove, double, copy, etc.) and asks what the first bin holds after each step. A setup like this was implemented because it is one of the purest forms of state tracking, which in turn would allow the model to learn the compression rather than resorting to other methods to shorten reasoning traces which could have adverse effects. This seems to work for generalization with Inkling 2 Mini.

In our initial probes, we found that the base Inkling 2 Mini model requires reasoning traces to evaluate these questions and is only able to achieve 5% accuracy on questions after 6 steps when trying to do direct evaluation. There are steep drop offs in accuracy on each step.

![Share of the base model's direct answers that are right, by the number of updates in the chain.](../figures/32-direct-answers.png)

Thus keeping reasoning on is a necessity when running any complex state tracking problems. The model was then ran with reasoning on in OpenRouter and we tested with eight replies to each question asked. In 300 questions and 2,400 responses, the base model only got three responses wrong. Responses averaged ~331 tokens.

We also tested whether prompting directly would have any effect here, in another probe we added a prompt asking for "a minimal draft of each step." Responses with this prompt surprisingly did worse overall, with an average of 398 tokens on tested questions vs 383 without the added prompt. Prompting the model does not effectively shorten the reasoning trace for state tracking problems, hence why we opted for an RL approach to teach the behavior on the model.

To train our RL adapter, we used Halo's offline GRPO with LoRA [15] rank 16 on seed 0. Using pooled data from 300 questions on a separate split, we made 282 training groups (2,256 responses) and held 18 validation groups (144 responses). We scored the responses weighted on tokens spent per response, our reward function is as follows:  
1-tokens/768 for a finished, correct answer; an incorrect answer scores zero and a cut-off (at 768) also scores zero. 


We did one epoch of Halo's offline GRPO on these training groups which had 71 optimizer steps on 32 responses per update. Training took ~30 minutes on an H200.

#### Supervised Fine-Tuning:

To see if this behavior was specific to RL, we also tested an SFT adapter which used the same pooled data for training. In this adapter, we trained by imitation and rewarded reproduction of the response in each group with the smallest token count. The SFT approach did not work as well as RL on tasks. It showed ~12% decrease in tokens spent per question in extended tests with new questions of the same type. When generalizing this to Reasoning Gym, it displayed around the same token performance, which was worse than the RL result.

### Results

On the trained bin tasks, we ran two different tests of 60 questions with data that the model was never exposed to with unique names for each bin, in these the trained model with the adapter outperformed the base model by cutting tokens by ~41% and cutting time spent by ~32% on average per task. Each reply was paired with one from the base model to maintain consistency. We also ran 2 more tests with different seeds from the generator and found the same savings held. The trained model also had the smaller token spend in every single pair of responses on the first test and in all but one pair on the second.

![The 60 development questions at three sampling seeds, 180 replies a model.](../figures/01-headline.png)

![The held-out questions that all three models answered.](../figures/07-held-out.png)

On generalization to other tasks, we benchmarked the trained model on a number of different areas. Each benchmark was run once per model with the same settings for both.

| Benchmark | Correct (base → RL) | Tokens per reply (base → RL) | Tokens saved |
|---|---|---|---|
| Reasoning Gym [9]| 95 → 95 | 471 → 354 | ~25% |
| CRUXEval-O [10]| 59 → 60 | 389 → 288 | ~26% |
| MATH-500 [11] and GSM8K [12]| 45 → 46 | 665 → 537 | ~19% |
| IFEval [13]| 68 → 69 | 753 → 582 | ~23% |
| Easy controls| 100 → 100 | 104 → 85 | ~18% |
| XRD calibration logs (synthetic)| 15 → 16 | 559 → 311 | ~44% |

On these four outside benchmarks, the RL adapter cut tokens by ~23% on average and maintained or improved accuracy in each.

![Share of generated tokens the RL adapter saves on each test.](../figures/13-tokens-saved-every-test.png)

Reasoning Gym is the closest to general state tracking with ten procedural task types (ab rewriting, string splitting, base conversion, binary alternation, counting bits, spelling backward, largest island and three kinds of arithmetic), we tested ten new questions of each. Both models got 95 of 100 right and the RL adapter used ~25% fewer tokens (471 vs 354). It also ran out of tokens less often, with 1 cutoff vs 4 for the base model, however it did also get 3 problems wrong that the base model did not. We think this is because it may have compacted things lossily when faced with a different type of state tracking that was still similar to what it was trained on.

![Reasoning Gym task by task.](../figures/16-reasoning-gym-by-task.png)

On code, CRUXEval-O asks the model to predict what a Python function returns. The RL adapter got 60 of 64 right vs 59 and used ~26% fewer tokens (389 vs 288). For math we used 30 MATH-500 problems and 20 GSM8K problems at the model's default reasoning effort, since we hypothesized that an adapter trained to compact states is most likely to lose answers where longer reasoning was crucial. This does not seem to be the case. The trained model got 46 of 50 right vs 45 on the base and used  ~19% fewer tokens (665 vs 537). Every wrong answer from either model was a response that ran out of tokens, 5 for the base model and 4 for the adapter, showing that no answers were dropped due to wrong evaluation.

![Mean generated tokens a reply on Reasoning Gym, CRUXEval-O and the math problems.](../figures/15-off-task-tokens.png)

IFEval checks whether the model follows written instructions about its answer (length, format, keywords). This checks the trained model's ability to reason with state compaction using words and language since it was trained on only numbers in responses and states. We thought that this would be where the trained model would struggle the most because it had never seen or compacted instructions or more abstract language and thus the compaction must be lossy. Surprisingly, the generalization to language held better than we though; all instructions were met on 69 of 80 prompts in the trained model vs 68 on the base, with ~23% fewer tokens. The caveat still exists though, the adapter ran out of tokens less often (2 vs 7) but missed an instruction in a finished answer more often (9 vs 5).

![IFEval: how each model's 80 replies ended.](../figures/20-ifeval-outcomes.png)

On 100 easy requests (simple instructions, facts, arithmetic, tool calls) both models got all 100. These are short replies of ~100 tokens, and here the adapter saved ~18% of tokens but was not reliably faster.

![Right answers on every test.](../figures/14-right-answers-every-test.png)

We also ran a small test on synthetic XRD calibration logs to test transfers to science-based tasks. The trained model was very effective at this and cut token spend by ~44% per task.

#### Evolved bin tasks:

We also changed the bin task itself in ways the adapter never trained on, which could show some more specific applications if post-trained on a different task.

- With lists twice as long (24 steps instead of 12): ~47% fewer tokens (668 vs 351) and ~40% less time.
- Questions that ask for the sum of two bins (must track and sum two bins at once), including ones that depend on two different starting counts: the adapter got all 80 right vs 77 on base, with ~42% fewer tokens.
- Questions about any bin, every training question asks about the first bin listed, thus a model could in principle score well while not fully tracking all 4 states. On 36 questions about a different bin both models got all 36 and the adapter used ~41% fewer tokens. On 36 questions about the first bin it got 35 vs 36.
- Arithmetic never seen in training: on the 23 held-out questions whose sequence of operations never appears in the training data, the adapter got 23 right vs 22 on base with ~42% fewer tokens.

![Lists of 24 steps, twice the trained length.](../figures/18-lists-of-24-steps.png)

![Questions that ask for the sum of two bins.](../figures/19-sum-of-two-bins.png)

![Questions about a bin listed first and about a bin listed later.](../figures/31-asking-about-any-bin.png)

![Held-out questions with a sequence of arithmetic the training never showed.](../figures/25-new-arithmetic.png)

#### Reward generalization:

We kept the same 282 training questions, sampled replies, reward values within each group, training seed and recipe. We changed which correct replies received the highest rewards. Favoring shorter replies produced 222 tokens per answer on average, shuffling the rewards produced 393, and favoring longer replies produced 594. The models answered 59, 59 and 46 of 60 questions correctly. This isolates the effect of reward assignment in this training setup. These are seed-2 controls, separate from the submitted seed-0 adapter.

[table: reward-assignment]

To check that the results on outside tasks comes from the reward and not just from fine-tuning on bin questions, we took two adapters trained on identical data with identical reward values. The only difference is which correct replies got the higher rewards, one was on the shortest reply using the same reward function and the other was shuffled on any correct answer. These were separate from the submitted adapter and were trained at a different seed. On the same 100 Reasoning Gym questions the shortest-first adapter used 323 tokens per reply vs 470 for the shuffled one (~31% fewer) and got 99 right vs 97. So rewarding shorter, correct work on the bin questions is what carries the token optimizations over to these outside tasks.

![Two adapters that differ only in which right replies earned more, on Reasoning Gym.](../figures/10-reward-assignment-off-task.png)

### Discussions & Limitations

Through this research we find that RL on simple state tracking problems has significant effects on cutting token usage and costs in an impressively generalizable way. Where in nearly all facets of benchmarks in many different areas, the trained model cuts token costs by more than ~20% and up to nearly half on specific problems. This validates our initial beliefs that a lot of reasoning traces are still inefficiently produced, even on an already post-trained model like Inkling 2 Mini. Over the millions of tasks ran by models every day, optimizing these token efficiencies can save a very salient amount of resources.

Additionally, due to the cheap nature of the training, which only used one epoch of offline GRPO and was in total around 30 minutes, this method is easy to use and widely adoptable. There is no costly precursor or live environment necessary to run this type of training which has nice benefits in cutting token usage. We hope that this method becomes useful in getting more out of token budgets and token spend for many people to create and solve on less.

#### Limitations:

We ran some tests with different seeds to prove that the results were not unique to the sampling on seed 0, however on external benchmarks we opted to only run one seed because of the extra costs associated with reruns. We felt that those initial tests were enough to validate that the behavior was not specific to the sampling method. While accuracy did hold for nearly all tests, we find that in some of the benchmarks the trained model was incorrect on 2-3 questions but gained them back because the base model timed out on more questions in the token limits set. Therefore we cannot definitively state that accuracy improved, but there is not enough evidence to also state that accuracy dropped because of the trained model. Thus we hold that accuracy held while token costs decreased significantly.

Our original hypothesis that Inkling 2 Mini might be able to hold state silently within its latent reasoning due to the loop architecture does not seem to be the case. When we ran silent RL and SFT with no reasoning, the trained model showed small improvements in the first few steps but then dropped accuracy over the next couple steps as well. While we still think that the richer representation space in the looped transformer might still benefit the state tracking behavior, silent state tracking does not hold up well.

![Share of direct answers that are right after training on answers alone.](../figures/22-answering-without-writing.png)

#### Future Work:

There are many open questions that we want to refine regarding this work. First, a wider suite of tasks to be tested would be interesting to see, here we use very well known math, coding, and general benchmarks, but we would like to see if this behavior generalizes to say writing, or other domain-specific tasks. We expect that it will, because state tracking is a crux in nearly all problems, however we haven't been able to empirically prove this due to time and resource limitations. Second, we also thought heavily about other problems that could be post-trained for state tracking, while in this project we chose to use bins which were what we thought the purest form of state tracking that would allow this behavior to be learnt the best, there could be many other forms. For example, we also designed an accounting version of this problem with 4 bank accounts and transactions that flow through them. We would like to further research what would allow the model to learn this behavior the best in a way that generalizes best to all problems. Lastly, we are curious on how this could impact other models, we expect that this is not something unique to Inkling 2 Mini; however, Inkling 2 Mini may have some benefits regarding the compression due to the looped architecture.

### Conclusion:

We introduce state tracking compression through reinforcement learning on Inkling 2 Mini and find that this behavior results in both substantial token optimization per task and generalizes very well to many common use cases in a wide range of areas. It can be proven that these gains come from training on a reward function weighted on token spend in state tracking datasets. Our empirical findings show generalization onto all tested benchmarks in a suite that includes math, coding, science, instruction, and general tasks with token spend cuts of more than ~20% and up to nearly half depending on the problem.

### How to reproduce:

Everything runs from our public fork of Halo with Halo 1.3.0 (image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`) on one H200. Our adapter is public at [erichyzhou/inkling-2-mini-state-tracking-lora](https://huggingface.co/erichyzhou/inkling-2-mini-state-tracking-lora), with the code on the [work branch](https://github.com/ericzhou12/halo/tree/work/competition/state_tracking) of the fork, the [training and validation data](https://huggingface.co/datasets/erichyzhou/inkling-2-mini-state-tracking-train) and the [evaluation data](https://huggingface.co/datasets/erichyzhou/inkling-2-mini-state-tracking-eval).

- Train the adapter: `bash competition/state_tracking/train.sh OUT`. From our clean checkout this took ~27 minutes and gave the submitted weights byte for byte.
- Score a model: `python -m competition.state_tracking.evaluate --split dev --model thinkingmachines/Inkling-2-Mini --out OUT --adapter ADAPTER_DIR`, and the same without `--adapter ADAPTER_DIR` for the base model.
- Reproduce the full comparison: `python -m competition.state_tracking.reproduce erichyzhou/inkling-2-mini-state-tracking-lora e7d89a9e12010ef07a568a5c73725371b2e62624`. We ran it once from a fresh clone with an empty model cache, it took 361 minutes and gave back all 360 replies of the headline test. Adding `--smoke` runs six questions in ~16 minutes in a time crunch.
- Keep the adapter unmerged, as the command does. In a simulation on samples of the base weights, merging the adapter and storing the result in BF16 rounded ~76% of the changed values back to the base value. We never ran a merged model.

### Third-party models and data:

- Base model: `thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. The training replies were sampled from the same model as hosted on OpenRouter (`thinkingmachines/inkling-2-mini`, provider `primeintellect/fp4`).
- Halo 1.3.0.
- Reasoning Gym 0.1.25, Apache-2.0.
- CRUXEval at commit `190faf16`, MIT.
- `HuggingFaceH4/MATH-500` at `6e4ed1a2` and `openai/gsm8k` at `740312ad`. Our repository holds the ids of the 50 problems.
- IFEval, from `google-research/google-research` at `e6890f85`, Apache-2.0.
- `thinkingmachines/TML-d24-varloop-research` at revision `422ff4f8301c1e26ffbc3ec999a16f4bb450e78c`, for one side test of loop passes that gave no reading.
- `Qwen/Qwen3-30B-A3B-Instruct-2507` on Nebius, for one grader trial that we did not use.

### Platforms used:

| Platform | What ran there | Why | Spend | Partner track |
|---|---|---|---|---|
| Modal | Training of the submitted adapter and most of the scoring, on H200s with the public Halo image | We needed H200s on demand that run the public Halo image unchanged | ~$370 of compute across the team's two accounts | Yes, `modal` |
| OpenRouter | Sampling the hosted base model for the probes and the training data | It hosts Inkling 2 Mini, so the sampling needed no GPU | ~$3 for Inkling 2 Mini | Yes, `openrouter` |
| White Circle | Trials of its policy API as an automatic grader of written steps, on synthetic text | To test whether written steps could be graded automatically. The trials did not pass, so no reward or score came from it | ~$11 of promotional credit across both accounts | Yes, `white-circle` |
| Nebius | One trial of Qwen3-30B-A3B as an automatic grader, on 56 synthetic notes | The same test with an open model. It did not pass, so no reward or score came from it | Under $0.01 of promotional credit | Yes, `nebius` |
| Hugging Face | The base model's weights, our adapter, our datasets and this page | Where the rules ask for the model, the data and the writeup | — | No |


### References:

1. Thinking Machines. *Inkling 2 Mini*. Hugging Face model `thinkingmachines/Inkling-2-Mini`, revision `fcd43a42`. [huggingface.co/thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
2. White Circle. *Halo*, version 1.3.0. [github.com/whitecircle/halo](https://github.com/whitecircle/halo)
3. Najoung Kim and Sebastian Schuster. *Entity Tracking in Language Models*. ACL 2023. [arXiv:2305.02363](https://arxiv.org/abs/2305.02363)
4. Yi Zhang, Arturs Backurs, Sébastien Bubeck, Ronen Eldan, Suriya Gunasekar and Tal Wagner. *Unveiling Transformers with LEGO: a synthetic reasoning task*. 2022. [arXiv:2206.04301](https://arxiv.org/abs/2206.04301)
5. Silei Xu, Wenhao Xie, Lingxiao Zhao and Pengcheng He. *Chain of Draft: Thinking Faster by Writing Less*. 2025. [arXiv:2502.18600](https://arxiv.org/abs/2502.18600)
6. Pranjal Aggarwal, Seungone Kim, Jack Lanchantin, Sean Welleck, Jason Weston, Ilia Kulikov and Swarnadeep Saha. *OptimalThinkingBench: Evaluating Over and Underthinking in LLMs*. 2025. [arXiv:2508.13141](https://arxiv.org/abs/2508.13141)
7. Bairu Hou, Yang Zhang, Jiabao Ji, Yujian Liu, Kaizhi Qian, Jacob Andreas and Shiyu Chang. *ThinkPrune: Pruning Long Chain-of-Thought of LLMs via Reinforcement Learning*. 2025. [arXiv:2504.01296](https://arxiv.org/abs/2504.01296)
8. Daman Arora and Andrea Zanette. *Training Language Models to Reason Efficiently*. NeurIPS 2025. [arXiv:2502.04463](https://arxiv.org/abs/2502.04463)
9. Zafir Stojanovski, Oliver Stanley, Joe Sharratt, Richard Jones, Abdulhakeem Adefioye, Jean Kaddour and Andreas Köpf. *Reasoning Gym: Reasoning Environments for Reinforcement Learning with Verifiable Rewards*. NeurIPS 2025. [arXiv:2505.24760](https://arxiv.org/abs/2505.24760)
10. Alex Gu, Baptiste Rozière, Hugh Leather, Armando Solar-Lezama, Gabriel Synnaeve and Sida I. Wang. *CRUXEval: A Benchmark for Code Reasoning, Understanding and Execution*. 2024. [arXiv:2401.03065](https://arxiv.org/abs/2401.03065). Data: [github.com/facebookresearch/cruxeval](https://github.com/facebookresearch/cruxeval)
11. Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song and Jacob Steinhardt. *Measuring Mathematical Problem Solving With the MATH Dataset*. NeurIPS 2021. [arXiv:2103.03874](https://arxiv.org/abs/2103.03874). Subset used: [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)
12. Karl Cobbe et al. *Training Verifiers to Solve Math Word Problems*. 2021. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168). Data: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)
13. Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou and Le Hou. *Instruction-Following Evaluation for Large Language Models*. 2023. [arXiv:2311.07911](https://arxiv.org/abs/2311.07911). Code: [google-research/instruction_following_eval](https://github.com/google-research/google-research/tree/master/instruction_following_eval)
14. Zhihong Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300). Introduces GRPO.
15. Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang and Weizhu Chen. *LoRA: Low-Rank Adaptation of Large Language Models*. 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)

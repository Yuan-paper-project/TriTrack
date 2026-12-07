# TriTrack

Three Tier Evaluation with inference optimization of SOTA models for asynchronous benchmarking.

The thesis makes three contributions, each in its own folder listed in the [table below](#repository-structure):

- **Three-tier evaluation** (`ThreeTierEval`): benchmarks all models in simulation (SiL), with inference on a Jetson AGX&nbsp;Orin (HiL) and on a real F1TENTH car (Physical Deployment).
- **Knowledge distillation** (`KnowledgeDistillation`): distils Alpamayo&nbsp;1.5's reasoning into the smaller Cosmos&nbsp;3 Edge for edge deployment.
- **Inference optimization** (`InferenceOptimization`): cuts the inference latency of five driving models on the Jetson AGX&nbsp;Orin by 1.9× to 15.1×.

## Repository structure

<table>
  <thead>
    <tr><th>Component</th><th>Folder</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><b>ThreeTierEval</b></td>
      <td><a href="ThreeTierEval/SiL"><code>ThreeTierEval/SiL</code></a></td>
      <td>Software-in-the-Loop: closed-loop evaluation of all models in CARLA&nbsp;0.9.15 on a digital twin of a real test site, using the Bench2Drive leaderboard.</td>
    </tr>
    <tr>
      <td><a href="ThreeTierEval/HiL"><code>ThreeTierEval/HiL</code></a></td>
      <td>Hardware-in-the-Loop: all models on the same digital-twin benchmark as SiL, with inference on a Jetson AGX&nbsp;Orin connected to CARLA over ROS&nbsp;2 (CycloneDDS over ZeroTier) and CARLA running asynchronously, so inference latency affects the drive. Evaluation-PC side; the Orin side is still to be added.</td>
    </tr>
    <tr>
      <td><a href="ThreeTierEval/PhysicalDeployment"><code>ThreeTierEval/PhysicalDeployment</code></a></td>
      <td>Evaluation on a real 1:10 F1TENTH car: all models run on a Jetson AGX&nbsp;Orin (JetPack&nbsp;6.2, ROS&nbsp;2 Humble containers) and follow recorded routes on the real test track, with the car's ROS&nbsp;2 Foxy stack for driving and localisation; route-tracking metrics (path ADE/FDE, completion).</td>
    </tr>
    <tr>
      <td><b>Knowledge Distillation</b></td>
      <td><a href="KnowledgeDistillation"><code>KnowledgeDistillation</code></a></td>
      <td>Distils the reasoning capabilities of NVIDIA's Alpamayo&nbsp;1.5 (teacher) into Cosmos&nbsp;3 Edge (student) for deployment on an edge device: labelled-cache generation from PhysicalAI-AV, LoRA-based supervised distillation of the chain-of-thought and trajectory tokens, and evaluation.</td>
    </tr>
    <tr>
      <td><b>Inference Optimization</b></td>
      <td><a href="InferenceOptimization"><code>InferenceOptimization</code></a></td>
      <td>Reduces the inference latency of five vision-language-action driving models (SimLingo, ORION, MindDrive, ReCogDrive, Alpamayo&nbsp;1.5) on a Jetson AGX&nbsp;Orin, with a self-contained acceleration module, offline Bench2Drive-mini benchmarks, environment setup and Orin reference results per model (1.9× to 15.1× speedup).</td>
    </tr>
  </tbody>
</table>

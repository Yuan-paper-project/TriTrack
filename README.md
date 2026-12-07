# TriTrack

Three Tier Evaluation with inference optimization of SOTA models for asynchronous benchmarking.

## Repository structure

<table>
  <thead>
    <tr><th>Component</th><th>Tier</th><th>Folder</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><b>ThreeTierEval</b></td>
      <td>SiL</td>
      <td><a href="ThreeTierEval/SiL"><code>ThreeTierEval/SiL</code></a></td>
      <td>Software-in-the-Loop: closed-loop evaluation of driving VLAs (SimLingo, ORION, MindDrive, ReCogDrive, Alpamayo&nbsp;1.5, a2e) in CARLA&nbsp;0.9.15 on a digital twin of a real test site, using the Bench2Drive leaderboard.</td>
    </tr>
    <tr>
      <td>HiL</td>
      <td><a href="ThreeTierEval/HiL"><code>ThreeTierEval/HiL</code></a></td>
      <td>Hardware-in-the-Loop: the same VLAs and digital-twin benchmark as SiL, with inference on a Jetson AGX&nbsp;Orin connected to CARLA over ROS&nbsp;2 (CycloneDDS over ZeroTier) and CARLA running asynchronously, so inference latency affects the drive. Evaluation-PC side; the Orin side is still to be added.</td>
    </tr>
    <tr>
      <td>Physical Deployment</td>
      <td><a href="ThreeTierEval/PhysicalDeployment"><code>ThreeTierEval/PhysicalDeployment</code></a></td>
      <td>Evaluation on a real 1:10 F1TENTH car: SimLingo, ORION and MindDrive run on a Jetson AGX&nbsp;Orin (JetPack&nbsp;6.2, ROS&nbsp;2 Humble containers) and follow recorded routes on the real test track, with the car's ROS&nbsp;2 Foxy stack for driving and localisation; route-tracking metrics (path ADE/FDE, completion).</td>
    </tr>
  </tbody>
</table>

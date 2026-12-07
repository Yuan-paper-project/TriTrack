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
      <td>Software-in-the-Loop: closed-loop evaluation of driving VLAs (SimLingo, ORION, MindDrive, ReCogDrive, Alpamayo&nbsp;1.5, a2e) in CARLA&nbsp;0.9.15 on the <code>complete_scene_3</code> digital twin, using the Bench2Drive leaderboard.</td>
    </tr>
    <tr>
      <td>HiL</td>
      <td><i>coming soon</i></td>
      <td>Hardware-in-the-Loop evaluation.</td>
    </tr>
    <tr>
      <td>Physical Deployment</td>
      <td><i>coming soon</i></td>
      <td>Evaluation on the physical vehicle.</td>
    </tr>
  </tbody>
</table>

# Structured Semantic Reasoning for Object-Goal Vision-and-Language Navigation

**Master's Thesis | MSc Robotics Engineering | UAS Technikum Wien**

## Research Overview

This work presents a structured semantic reasoning framework for object-goal vision-and-language navigation in simulated indoor environments.

The proposed approach integrates precomputed 3D semantic maps, vision-language models, RGB-D perception and explicit navigation state management within the Habitat simulation framework. By combining persistent spatial object memory with live visual observations, the framework enables semantic target grounding, adaptive navigation strategy selection and multi-view target confirmation without task-specific navigation policy training.

The experimental evaluation comprises 9,000 episode records across 36 indoor scenes from the HM3D-OVON benchmark. The hybrid configuration achieved a success rate of 18.3%, compared to 14.0% for map-guided navigation and 12.7% for vision-guided navigation, demonstrating the benefits of combining complementary semantic and visual information under the evaluated simulation conditions.

## Project Overview

| Category | Details |
| --- | --- |
| Project Type | Master's Thesis |
| Research Domain | Embodied AI, Autonomous Navigation, Semantic Reasoning |
| Programming Language | Python |
| Simulation Environment | Habitat-Lab, Habitat-Sim |
| Semantic Mapping | DualMap |
| Vision-Language Model | Qwen3-VL |
| Frameworks and Tools | PyTorch, Transformers, Docker |
| Dataset and Benchmark | HM3D-OVON |
| Evaluation Scope | 36 scenes, 3,000 episode records per navigation mode |

## System Architecture

The proposed framework consists of two interconnected stages: offline semantic mapping and online object-goal navigation.

During the offline stage, posed RGB-D observations are processed into a structured spatial object inventory. During online navigation, the agent combines this inventory with live visual observations to select navigation targets, determine navigation strategies and confirm goal completion.

![Overall system architecture](docs/assets/Masterthesis_full_pipeline.svg)

*Figure 1: Overview of the proposed navigation framework.*

The architecture separates semantic perception, spatial memory, high-level reasoning and geometric motion execution. This modular structure allows individual information sources to be evaluated independently while retaining shared navigation control and motion execution mechanisms.

## Technical Contributions

- Design and implementation of a hybrid semantic navigation architecture.
- Integration of Habitat RGB-D capture with the DualMap semantic mapping framework.
- Implementation of coordinate transformations between Habitat and DualMap.
- Development of a structured spatial object inventory containing semantic labels and world-frame coordinates.
- Implementation of semantic candidate ranking, depth-based visual grounding and temporal object tracking.
- Development of a navigation state controller incorporating strategy selection, exploration, recovery and multi-view target confirmation.
- Implementation of an experimental framework for hybrid, map-guided and vision-guided navigation.
- Quantitative performance evaluation, benchmark comparison and qualitative failure analysis.

## Navigation Methodology

The proposed framework combines pretrained perception and reasoning models with explicit navigation states without task-specific navigation policy training.

### 1. Semantic Mapping and Spatial Memory

A separate Habitat coverage pass collects RGB-D observations, camera intrinsics and globally aligned camera poses.

DualMap processes these observations using open-vocabulary object detection, instance segmentation and vision-language embeddings to reconstruct persistent 3D object instances.

![Offline semantic mapping pipeline](docs/assets/Masterthesis_offline_pipeline.svg)

*Figure 2: Offline semantic mapping and spatial object inventory generation.*

The reconstructed objects are subsequently processed into a compact spatial inventory containing semantic labels and world-frame coordinates. This representation allows the navigation agent to retrieve candidate object locations during execution without reconstructing the environment online.

The mapping pipeline incorporates the following pretrained models:

| Model | Function |
| --- | --- |
| YOLO-World | Open-vocabulary object detection |
| SAM-L | Object instance segmentation |
| CLIP ViT-B/16 | Semantic vision-language embeddings |

These models operate within the DualMap mapping framework, while the resulting spatial object inventory provides structured environmental knowledge for the proposed navigation system.

### 2. Semantic and Visual Target Grounding

The navigation framework supports two complementary sources of target information:

- **Map-based grounding:** Candidate object locations are retrieved and ranked using the precomputed semantic object inventory.
- **Vision-based grounding:** Qwen3-VL analyzes live RGB observations, generates scene inventories and identifies target bounding boxes.

Visual detections are tracked across consecutive observations. Depth measurements, camera geometry and simulator pose information are used to project detected targets into world coordinates.

This allows the agent to translate semantic observations into spatial navigation targets.

### 3. Structured Navigation Reasoning

The navigation controller uses structured candidate information, current observations and recent navigation events to determine the active navigation strategy.

![Navigation state machine](docs/assets/Mastherthesis_statemachine.svg)

*Figure 3: Navigation state machine with strategy selection, recovery and target confirmation.*

The state machine coordinates the following navigation behaviors:

| Navigation Behavior | Function |
| --- | --- |
| Map Tracking | Navigation towards a candidate location retrieved from semantic memory |
| Vision Tracking | Navigation towards a target identified through live visual perception |
| Exploration | Searching the environment when reliable target information is unavailable |
| Recovery | Responding to blocked movement, lost targets and navigation failures |
| Vision Confirmation | Verifying target detections across multiple observations before stopping |

The combination of model-based reasoning and explicit state transitions allows the agent to reconsider previous decisions, respond to failures and switch between available information sources.

### 4. Motion Execution

The agent supplies a target coordinate to Habitat's shortest-path follower, which uses the simulator's navigation mesh to produce discrete navigation actions.

All evaluated configurations use simulator-provided pose information and shared geometric navigation support.

The semantic decision system determines **where to navigate, when to reconsider a target and when to stop**, while Habitat handles geometric path execution.

## Experimental Evaluation

The experimental evaluation addresses two primary research questions:

1. Does combining structured offline semantic map information with live visual observations improve object-goal navigation success and efficiency?
2. Can a modular navigation framework achieve competitive benchmark performance without task-specific navigation policy training?

Experiments were conducted across 36 indoor scenes from the HM3D-OVON validation subset.

### Experimental Configurations

Three navigation configurations were evaluated, each containing 3,000 matching scene, episode and category records.

![Overview of experimental navigation configurations](docs/assets/Mastherthesis_Experiments_Overview.svg)

*Figure 4: Overview of the three experimental navigation configurations.*

| Configuration | Target Selection Strategy |
| --- | --- |
| Hybrid | Combines semantic map information and live visual observations |
| Map-guided | Selects candidate targets using the precomputed semantic map |
| Vision-guided | Selects candidate targets using live vision-language observations |

The configurations differ in the information available for candidate target selection. Motion execution, navigation control and recovery mechanisms remain shared.

Map-guided episodes can still use visual confirmation. Offline semantic maps were constructed using privileged simulator access to the evaluation scenes.

### Evaluation Metrics

Performance was evaluated using three navigation metrics:

| Metric | Description |
| --- | --- |
| Success Rate (SR) | Percentage of successfully completed navigation episodes |
| SPL | Success weighted by Path Length, accounting for navigation success and path efficiency |
| Soft-SPL | Soft Success weighted by Path Length, additionally accounting for partial progress towards the goal |

### Quantitative Results

The hybrid configuration achieved the highest success rate, SPL and Soft-SPL among the three evaluated configurations.

![Success rate comparison across navigation configurations](docs/assets/success_rate_comparison.png)

*Figure 5: Success rate comparison across the three experimental configurations.*

| Navigation Mode | Successful Episodes | Success Rate | SPL | Soft-SPL |
| --- | ---: | ---: | ---: | ---: |
| **Hybrid** | **548 / 3,000** | **18.3%** | **0.143** | **0.268** |
| Map-guided | 420 / 3,000 | 14.0% | 0.126 | 0.163 |
| Vision-guided | 381 / 3,000 | 12.7% | 0.078 | 0.205 |

Compared to vision-guided navigation, the hybrid configuration achieved approximately 44% higher relative success rate and 83% higher relative SPL, resulting in 167 additional successful navigation episodes.

Compared to map-guided navigation, the hybrid configuration achieved approximately 30% higher relative success rate, resulting in 128 additional successful episodes.

These results indicate that the two information sources provide complementary benefits within the evaluated navigation framework.

Success rates use all 3,000 records per configuration. SPL and Soft-SPL use 2,856 numeric observations per configuration, with 144 missing values excluded.

## Comparison with Published Baselines

To assess the competitiveness of the proposed framework, the experimental results were compared against the published baselines from Yokoyama et al. (2024):

[HM3D-OVON: A Dataset and Benchmark for Open-Vocabulary Object Goal Navigation](https://doi.org/10.1109/IROS58592.2024.10802709)

Both the proposed framework and the published methods were evaluated on the HM3D-OVON benchmark. The comparison includes imitation learning, reinforcement learning and modular navigation approaches.

### Success Rate Comparison

Success rate measures the ability of each navigation approach to successfully complete object-goal navigation episodes.

![Success rate comparison with published baselines](docs/assets/baseline_comparison_SR.png)

*Figure 6: Success rate comparison between the proposed configurations and published HM3D-OVON baselines.*

Among the three proposed configurations, the hybrid approach achieved the highest success rate at 18.3%, without task-specific navigation policy training.

The comparison places the proposed approach within the broader context of existing object-goal navigation methods evaluated on the same benchmark.

### Path Efficiency Comparison

While success rate measures goal completion, SPL additionally considers the efficiency of the executed navigation path. This provides a complementary perspective on navigation performance.

![SPL comparison with published baselines](docs/assets/baseline_comparison_SPL.png)

*Figure 7: SPL comparison between the proposed configurations and published HM3D-OVON baselines.*

The proposed hybrid configuration achieved an SPL of 14.3%, exceeding several published imitation learning and reinforcement learning baselines.

| Method | SPL |
| --- | ---: |
| DAgRL+OD | 19.9% |
| VLFM | 19.6% |
| **Proposed Hybrid** | **14.3%** |
| **Proposed Map-guided** | **12.6%** |
| DAgRL | 7.9% |
| **Proposed Vision-guided** | **7.8%** |
| RL | 7.5% |
| DAgger | 4.7% |
| BCRL | 2.8% |
| BC | 1.9% |

Although VLFM and DAgRL+OD achieved higher SPL values, the proposed hybrid configuration exceeded several policy-trained baselines in the reported comparison.

These results illustrate the potential of combining structured semantic memory with vision-language reasoning without task-specific navigation policy training.

All methods share the HM3D-OVON benchmark. Differences in evaluation subsets, mapping assumptions, environmental information and navigation support should nevertheless be considered when interpreting the results.

## Navigation Behavior and Failure Analysis

Beyond aggregate navigation metrics, the experimental evaluation investigates behavioral differences between the three navigation configurations, visual target detection and failure characteristics.

### Behavioral Volatility

State switching frequency provides insight into the behavioral dynamics of the navigation controller and its response to changing target information during execution.

![Navigation state switching analysis](docs/assets/behavioral_voltatility.png)

*Figure 8: Distribution of navigation state switches across the three experimental configurations.*

The majority of episodes exhibit no recorded state switches. At least one state switch was recorded in 17.1% of hybrid episodes, 24.2% of map-guided episodes and 16.5% of vision-guided episodes.

Among episodes with state transitions, hybrid and vision-guided navigation exhibit more frequent repeated switching, whereas map-guided navigation is predominantly characterized by a smaller number of transitions.

These distributions highlight differences in navigation behavior and the interaction between target selection, tracking and recovery mechanisms. State switching frequency alone does not establish navigation quality or efficiency.

### Visual Target Detection

The timing of visual target detection provides additional insight into the influence of semantic map guidance on online perception.

![Cumulative visual target detection](docs/assets/lvlm_detection_histogram.png)

*Figure 9: Cumulative distribution of recorded visual target detection over navigation episode steps.*

The hybrid configuration exhibits earlier visual target detection across much of the recorded distribution compared to vision-guided navigation.

This observation suggests that structured spatial information can support the visual search process by guiding the agent towards semantically relevant locations.

Visual target detection alone does not establish correct target identification or successful navigation.

### Failure Proximity Analysis

Binary success metrics do not distinguish between episodes terminating close to the target and episodes failing at substantial distances from the goal.

The distribution of final goal distances therefore provides a complementary perspective on navigation failures.

![Final goal distance distribution for failed episodes](docs/assets/failure_proximity_histogram.png)

*Figure 10: Distribution of final distances to the goal for failed navigation episodes. The dashed line indicates the 1.0 m success distance threshold.*

The hybrid and vision-guided configurations exhibit a higher concentration of failed episodes at shorter goal distances than the map-guided configuration.

This analysis complements the aggregate success and path efficiency metrics by characterizing the spatial proximity of unsuccessful navigation attempts.

## Representative Navigation Episodes

Individual navigation episodes provide additional insight into the interaction between semantic memory, visual perception and target confirmation.

Two representative episodes illustrate successful hybrid navigation and a false positive target confirmation during vision-guided navigation.

<table>
  <tr>
    <th width="50%">Successful Hybrid Navigation</th>
    <th width="50%">Vision-Guided Confirmation Failure</th>
  </tr>
  <tr>
    <td align="center" valign="middle">
      <img src="docs/assets/hybrid_refrigerator_success.png"
           height="250"
           alt="Successful hybrid navigation trajectory">
    </td>
    <td align="center" valign="middle">
      <img src="docs/assets/vision_only_decorative_plant_failure_corrected.png"
           height="250"
           alt="Failed vision-guided navigation trajectory">
    </td>
  </tr>
</table>

*Figure 11: Top-down visualizations of two recorded navigation trajectories. The green circle indicates the initial agent position, the blue line represents the executed trajectory and the magenta cross indicates the final agent position rather than the ground-truth target location.*

| Episode Metric | Successful Hybrid Episode | Failed Vision-Guided Episode |
| --- | --- | --- |
| Target Object | Refrigerator | Decorative Plant |
| Navigation Mode | Hybrid | Vision-guided |
| Scene ID | 00876 | 00894 |
| Episode ID | 33 | 16 |
| Benchmark Outcome | Success | Failure |
| Internal Termination State | Goal Confirmed | Goal Confirmed |
| Episode Steps | 108 | 143 |
| SPL | 0.980 | 0.000 |
| Final Distance to Goal | 0.98 m | 28.81 m |

### Successful Hybrid Navigation

In the refrigerator episode, the navigation controller repeatedly transitioned between map-driven and vision-driven behavior.

The agent successfully completed the episode in 108 steps, achieving an SPL of 0.980. This illustrates how complementary semantic and visual information can support successful navigation while maintaining high path efficiency.

### Target Confirmation Failure

In the decorative plant episode, the navigation controller reported successful target confirmation and terminated the episode. However, the agent stopped 28.81 m from the benchmark goal.

Despite both episodes terminating with the internal state `Goal Confirmed`, only the refrigerator episode satisfied the benchmark success criteria.

This distinction highlights the limitations of semantic target grounding and confirmation based on pretrained vision-language models. Internal confirmation does not necessarily establish correct object identification or successful navigation.

### Semantic Map Coverage

Missing usable map targets accounted for 2,006 of the 2,580 map-guided failures in the log-derived failure analysis.

This illustrates the dependence of map-guided navigation on semantic map completeness and reconstruction quality.

Live visual observations can complement incomplete spatial inventories by providing additional target information during execution.

## Key Findings

- Combining semantic map information with live visual observations achieved the highest success rate, SPL and Soft-SPL among the proposed configurations.
- Structured spatial object inventories provide useful navigation guidance but depend on semantic map coverage and reconstruction quality.
- Live vision-language perception can complement incomplete semantic maps.
- The hybrid configuration exhibits earlier recorded visual target detection across much of the detection distribution.
- The hybrid approach exceeded several published policy-trained baselines in terms of SPL.
- Target grounding and confirmation remain important sources of navigation failure.
- Modular navigation using pretrained models can achieve competitive performance against selected benchmark baselines without task-specific navigation policy training.

## Experimental Scope and Limitations

The research evaluates object-goal navigation in static simulated indoor environments.

The experimental framework relies on precomputed semantic maps generated using offline scene access, simulator-provided pose information and Habitat's navigation mesh and shortest-path follower.

The proposed contribution focuses on semantic grounding, spatial reasoning, navigation strategy selection and target confirmation rather than independent localization or geometric path planning.

Transfer to physical robotic platforms has not been evaluated. The experimental room-ranking branch in the current repository snapshot also remains unevaluated.

Exact reproduction of the archived experiments requires compatible dataset and model versions, external dependencies and the original resolved experiment configurations.

## Repository Structure

| Path | Description |
| --- | --- |
| `src/dualmap_scripts/` | RGB-D capture, semantic mapping integration and spatial object inventory generation |
| `src/agent.py` | Navigation reasoning and state management |
| `src/tracker.py` | Temporal object tracking |
| `src/tools.py` | Semantic map utilities, geometric processing, prompts and logging |
| `src/main.py` | Navigation episode execution |
| `src/experiment_runner.py` | Experimental configuration and navigation mode orchestration |
| `src/plotting_scripts_claude/` | Quantitative evaluation, metric summaries and failure analysis |
| `configs/` | Habitat and semantic mapping configuration |
| `Docker/` | Container definition and execution environment |
| `docs/assets/` | Original thesis figures and experimental visualizations |

## Execution Environment

### Experimental Hardware

All experiments were conducted on a single desktop workstation.

| Component | Specification |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4090, 24 GB VRAM |
| CPU | Intel Core i5-13400F |
| System Memory | 64 GB RAM |
| Operating System | Ubuntu 24.04 LTS |

GPU acceleration was used for semantic mapping, object detection, instance segmentation, vision-language embeddings and online model inference.

Navigation control and geometric reasoning were executed on the CPU.

### Experimental Workflow

The experimental workflow consists of:

1. Preparing the HM3D-OVON scene data and pretrained model weights.
2. Configuring the Habitat and DualMap environments.
3. Collecting posed RGB-D observations.
4. Generating semantic maps and spatial object inventories.
5. Configuring navigation modes and experiment parameters.
6. Executing navigation episodes.
7. Analyzing navigation performance and failure cases.

The repository contains the corresponding implementation modules, configuration files, experiment scripts and container definitions.

## Academic Context

**Thesis:** Structured Semantic Reasoning for Object-Goal Vision-and-Language Navigation

**Degree:** Master of Science in Engineering

**Program:** Robotics Engineering

**Institution:** University of Applied Sciences Technikum Wien, Vienna, Austria

**Research Areas:** Embodied AI, Autonomous Navigation, Vision-Language Models, Semantic Mapping and Spatial Reasoning

## Acknowledgements and References

This research builds upon existing research frameworks, datasets, pretrained models and open-source software.

### Simulation, Datasets and Benchmarks

- [Habitat-Sim](https://github.com/facebookresearch/habitat-sim): 3D simulation, sensor observations and geometric navigation.
- [Habitat-Lab](https://github.com/facebookresearch/habitat-lab): Navigation tasks, agent control and evaluation.
- [HM3D](https://github.com/matterport/habitat-matterport-3dresearch): Photorealistic 3D indoor environments. [Research Paper](https://openreview.net/forum?id=-v4OuqNs5P)
- [HM3D-OVON](https://naoki.io/ovon): Open-vocabulary object-goal navigation benchmark. [Research Paper](https://doi.org/10.1109/IROS58592.2024.10802709)

### Semantic Mapping and Pretrained Models

- [DualMap](https://github.com/Eku127/DualMap): Open-vocabulary semantic mapping and persistent 3D object representations.
- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL): Vision-language perception and high-level navigation reasoning.
- [YOLO-World](https://github.com/AILab-CVC/YOLO-World): Open-vocabulary object detection within DualMap.
- [Segment Anything](https://github.com/facebookresearch/segment-anything): Object instance segmentation within DualMap.
- [CLIP](https://github.com/openai/CLIP): Vision-language embeddings for semantic object representation within DualMap.

### Supporting Software

- [PyTorch](https://github.com/pytorch/pytorch)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Open3D](https://github.com/isl-org/Open3D)
- [OpenCV](https://github.com/opencv/opencv)
- [NumPy](https://github.com/numpy/numpy)
- [SciPy](https://github.com/scipy/scipy)
- [Matplotlib](https://github.com/matplotlib/matplotlib)
- [HDBSCAN](https://github.com/scikit-learn-contrib/hdbscan)

### Selected Academic References

- Szot et al. (2021). **Habitat 2.0: Training Home Assistants to Rearrange their Habitat.** NeurIPS.
- Ramakrishnan et al. (2021). **Habitat-Matterport 3D Dataset (HM3D): 1000 Large-Scale 3D Environments for Embodied AI.** NeurIPS Datasets and Benchmarks.
- Yokoyama et al. (2024). **HM3D-OVON: A Dataset and Benchmark for Open-Vocabulary Object Goal Navigation.** IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS).
- Jiang et al. (2025). **DualMap: Online Open-Vocabulary Semantic Mapping for Natural Language Navigation in Dynamic Changing Scenes.** IEEE Robotics and Automation Letters.
- Yokoyama et al. (2024). **VLFM: Vision-Language Frontier Maps for Zero-Shot Semantic Navigation.** IEEE International Conference on Robotics and Automation (ICRA).

Further methodological background and academic references are provided in the master's thesis.

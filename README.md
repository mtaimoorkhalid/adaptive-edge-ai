# Adaptive edge AI for drones

A drone takes a picture and has to know what is in it. It can run a small AI model on board, which is fast but makes more mistakes. Or it can send the picture to a computer on the ground with a bigger model, which is more accurate, but only works if the connection is good.

We wanted to know when it is worth sending the picture. So we built a small system that decides this for every picture.

This was a pair project in the Tiny Machine Learning course at Stockholm University, autumn 2026. I built the setup, wrote the code and wrote the report.

![The Raspberry Pi and the laptop, and what is sent between them](images/setup.png)

We did not have a real drone. A Raspberry Pi 5 plays the drone and a laptop plays the ground station. They talk over home Wi-Fi, and we add a delay in software to act like a slower radio link.

## How it decides

An answer is only useful if it comes within 100 ms. Before sending a picture, the Pi calculates how long it will take:

```
picture size / bandwidth + 20 ms round trip + 22.2 ms network and server + 10 ms margin
```

If this is 100 ms or less, it sends the picture. If not, it uses its own small model. If the sending fails, it also uses its own model, so there is always an answer.

## Results

We tested three ways on the same 120 pictures, while the connection changed from good to weak to dead and back. The chart shows how many answers were correct and also on time.

![Correct and on-time answers for the three ways](images/comparison.png)

| | Easy pictures | Hard pictures | Late or no answer (easy pictures) |
| --- | --- | --- | --- |
| Only the Pi | 95.0% | 61.7% | 0 of 120 |
| Always send | 59.2% | 46.7% | 49 of 120 |
| **Decide for each picture** | **98.3%** | **70.8%** | **0 of 120** |

The hard pictures are the same test pictures, but rotated, brighter, darker, blurred or partly covered.

### How good must the connection be?

A normal picture arrives in time down to about 2.5 Mbit/s. If 95% of the pictures must be on time, it needs 5 Mbit/s.

![Response time for each bandwidth](images/bandwidth.png)

### What INT8 does to the models

INT8 means the model uses small whole numbers instead of decimals. We measured both versions on the Pi.

| Model | Version | Size | Accuracy (37 pictures) | Model time |
| --- | --- | --- | --- | --- |
| Small, MobileNetV2 96x96 | FP32 | 1.67 MB | 100% | 0.51 ms |
| Small, MobileNetV2 96x96 | INT8 | 0.63 MB | 94.6% | 0.28 ms |
| Large, MobileNetV2 160x160 | FP32 | 9.24 MB | 100% | 4.66 ms |
| Large, MobileNetV2 160x160 | INT8 | 2.79 MB | 100% | 1.78 ms |

The models got 62 to 70% smaller and 1.8 to 2.6 times faster. Only the small one lost accuracy.

## Things we learned

- **Prepare the pictures the same way everywhere.** Only changing how a picture is resized moved the accuracy of the same model from 94.6% to 89.2%.
- **Measure on the real device.** Edge Impulse estimated that INT8 would be slower on the Pi 5. When we measured it, it was faster.
- **Leave some margin.** Without the extra 10 ms, two answers came too late.

## What is not good yet

- There was no real drone and no real radio link. A real link also loses data and changes while you are sending.
- The rule needs to know the bandwidth. We gave it the number. On a real drone it has to be estimated.
- The 37 test pictures are easy, and some look almost the same as the training pictures. That is why we also made the hard ones.
- On the easy pictures, the small FP32 model got 100% on the Pi in 1.80 ms, so there you would not need to send anything. We did not test that model on the hard pictures.
- We ran the connection tests one time for each setting, and we did not measure battery use.

![Accuracy of both models on each kind of hard picture](images/hard-images.png)

## Run it

The pictures and the trained models are not in this repo. We trained the models in [Edge Impulse](https://edgeimpulse.com/) with three classes: background, parakeet and robot. To run it, export your own from there:

- `data/` with `info.labels` and the `training` and `testing` folders
- `models/` with `dev_mnv2_96_035_int8.lite` for the Pi and `gs_mnv2_160_f32.lite` for the ground station

Run everything from the main folder. On both computers:

```
pip install -r requirements.txt
```

On the laptop:

```
python ground_station/server.py
```

On the Pi, with the address of the laptop:

```
export SERVER=http://<laptop-ip>:5000
python pi/bench_device.py
python pi/bench_offload.py
python pi/bench_sweep.py
MARGIN_MS=10 OUT_DIR=results/switch_m10 python pi/bench_switch.py
```

For the hard pictures:

```
python pi/make_hard_set.py
DATA_DIR=data_hard python pi/check_accuracy.py
DATA_DIR=data_hard SHUFFLE=1 MARGIN_MS=10 OUT_DIR=results/switch_hard_m10 python pi/bench_switch.py
```

The server has no login, so only run it on your own network.

## Files

| File | What it does |
| --- | --- |
| `ground_station/server.py` | Gets a picture, runs the large model and sends back the answer |
| `pi/bench_switch.py` | Compares the three ways. The rule is in here |
| `pi/bench_sweep.py` | Tests sending at 13 different bandwidths |
| `pi/bench_offload.py` | Tests sending over normal Wi-Fi without extra delay |
| `pi/bench_device.py` | Tests speed and accuracy of all models on the Pi |
| `pi/make_hard_set.py` | Makes the hard pictures |
| `pi/check_accuracy.py` | Accuracy on each kind of hard picture |
| `pi/dup_check.py` | Looks for test pictures that are almost the same as training pictures |
| `pi/check_models.py` | Quick test that the models load |
| `pi/analyze_results.py` | Extra numbers from the saved results |

## License

You're welcome to read the code and learn from it. If you'd like to use it in your own project, please send me a message first. I'm happy to hear from you. The details are in the [LICENSE](LICENSE) file.

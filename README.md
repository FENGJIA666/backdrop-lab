# Backdrop Lab

A shape classifier gets **64/64** on its first test. Change the color behind each of the same 64 shapes and it gets **0/64**. Backdrop Lab is a browser experiment for teaching shortcut learning. Students can inspect a mistake, change the training examples and measure which predictions they repair.

## Run the lab

Download and extract the repository, or clone it. From the folder containing `index.html`, start a local server with Python 3.

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

Open [Backdrop Lab in your browser](http://127.0.0.1:8000/). Training and prediction run on your device. Press Ctrl+C in the terminal to stop the server.

## Teach the experiment

1. **Predict.** Show the training tray. All 32 circles sit on blue and all 32 triangles sit on amber. Have students write down what the classifier will call a circle on amber before anyone clicks.
2. **Test one change.** Choose **Train classifier**, keep **Circle** selected and choose **Swap background**. The model now calls the circle a triangle. Its outline and position are identical in the two pictures.
3. **Compare the repairs.** Choose **Repair training set**, select **16** and choose **Retrain classifier**. Read the swapped-color score and inspect the amber circle. Select **64** and retrain to see which result changes again.

**Exit ticket.** Cite two scores from a controlled comparison. What changed between those runs or test conditions, what stayed the same, and which other visual clue would you vary next?

## Results you can reproduce

The default seed is 42. Each training run starts with the original tray and adds the selected number of counterexamples, half amber circles and half blue triangles. Every run is scored on the same 64 held-out shapes. Each shape appears once in its original colors and once with the colors swapped.

| Counterexamples added | Training images | Correct in original colors | Correct in swapped colors | Same amber circle predicted as |
| ---: | ---: | ---: | ---: | --- |
| 0 | 64 | 64/64 | 0/64 | Triangle |
| 16 | 80 | 64/64 | 36/64 | Triangle |
| 32 | 96 | 64/64 | 64/64 | Circle |
| 48 | 112 | 64/64 | 64/64 | Circle |
| 64 | 128 | 64/64 | 64/64 | Circle |

With 16 added examples, 36 previously missed shapes are classified correctly on the swapped backgrounds. The displayed amber circle is among the 28 still missed. Comparing the single prediction with the group score gives students two different pieces of evidence about the same repair.

## Inside the classifier

`core.mjs` generates each 64 × 64 image. The four corner pixels estimate the background color. The fraction of the silhouette’s bounding box covered by foreground pixels supplies a shape measurement. A binary logistic regression learns weights for those two measurements from labeled training images and reads only pixel data when classifying a new picture.

Run the checks with Node.js 22 from the repository folder.

```sh
node --test core.test.mjs
```

The checks verify that training and test scenes are distinct, that each background pair shares the same outline and that predictions follow the pixels when image metadata is deliberately mislabeled. They also recompute the displayed scores from the individual predictions.

## Project origins

Backdrop Lab began during the STEM2Connect AI Hackathon in November 2026 for the **Education** track. The image generator, classifier, paired evaluation, interactive lesson, tests and demo were developed for this event. The application uses HTML, CSS, JavaScript, Canvas and system fonts. It generates its own images and labels and has no external dataset, model weights, hosted AI service or third-party runtime dependency.

## Development credit

Developed with AI assistance from OpenAI Codex.

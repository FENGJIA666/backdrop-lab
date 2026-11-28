# Backdrop Lab

Can a shape classifier recognize the same circle after its blue background turns amber? Backdrop Lab is a browser experiment for students learning about **shortcut learning**. Train a classifier, change one picture, then test whether the effect holds across 64 shapes it has never seen during training.

## Run the lab

Download this repository using **Code → Download ZIP** and extract it, or clone it with Git. Open a terminal in the folder containing `index.html` and start a local web server with Python 3.

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

Open [the local lab](http://127.0.0.1:8000/) in a modern browser with JavaScript enabled. All dependencies ship in the repository or are built into the browser. Press Ctrl+C in the terminal to stop the server.

## Try a classroom experiment

1. **Predict.** The training tray contains 32 blue circles and 32 amber triangles. Ask a student what label the model will give an amber circle, and why.
2. **Test.** Choose **Train classifier**, keep **Circle** selected, and choose **Swap background**. The blue circle is classified as a circle. The same outline on amber is classified as a triangle.
3. **Repair.** Choose **Repair training set**, select 16 counterexamples, and choose **Retrain classifier**. Look at both score rows. Try again with 64 counterexamples. Which images gave the model evidence that a blue shape can be a triangle?

At the default seed of 42, each retraining starts with the original 64 training images and adds the selected number of counterexamples. Half the added images are amber circles and half are blue triangles. The two test conditions use the **same 64 held-out scenes**. Both the shape and its position stay fixed in each pair.

| Counterexamples added | Total training images | Correct on original colors | Correct on swapped colors |
| ---: | ---: | ---: | ---: |
| 0 | 64 | 64/64 | 0/64 |
| 16 | 80 | 64/64 | 36/64 |
| 64 | 128 | 64/64 | 64/64 |

The original-color test gives all three models the same perfect score. The swapped-color test reveals how much the predictions change when the usual color clue breaks. The scores describe these generated shapes and backgrounds. Real photographs and classroom learning outcomes would need their own evaluations.

## How the model works

`core.mjs` draws each 64 × 64 image and takes two measurements from its pixels. The four corners estimate the background's color. The fraction of a tight bounding box filled by the silhouette gives a clue to the shape. A binary logistic regression learns weights for those measurements from labeled training images. At prediction time it receives just the pixels. The browser fits a fresh model on each training run.

Run the checks from the same folder using Node.js 22.

```sh
node --test core.test.mjs
```

The tests check that training and test scenes are distinct, that paired images keep the same shape, and that changing a text label attached to an image cannot change the prediction. They also recompute the displayed scores from individual predictions.

## Project origins and credits

Backdrop Lab was built during the STEM2Connect AI Hackathon in November 2026 for the **Education** track. Work during the event included the image generator, classifier, paired evaluation, interactive lesson, tests and demonstration materials. The project started during the event with no earlier application or dataset.

OpenAI Codex helped design the experiment, wrote the application and tests, ran verification, and prepared the documentation and demo materials. The AI feature students interact with is the small logistic regression model they train in their own browser.

The application generates its own images and training labels and draws its logo in CSS. It uses browser APIs and locally available fonts. The application has no bundled third-party libraries, font files, external datasets, model weights, remote AI services or API key requirements.

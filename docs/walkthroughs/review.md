# Review and correct a panorama

Run the demo and start the review station using the README command. Inspect instances and background layers with the **Masks** and **Boxes** toggles. Select **Uncertain objects** to include abstained detections and low scores. The panorama also includes missed objects, visible in the attached reference metrics. [Prediction assembly](../../src/scene_census/predict.py)

Select an annotation and edit its category, original box edges or pixel polygon. Zoom changes the view and your raw pixel cursor position. Shift-drag pans. Attach the demo reference to compute image and class-level scores before and after edits and use **Export edits** to save your corrected scene. [Canvas](../../src/scene_census/static/app.js), [edit transaction](../../src/scene_census/review.py)

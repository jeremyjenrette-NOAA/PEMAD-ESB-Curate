-- One identity per person: Jeremy's labeler work was filed under his name and
-- the reviews imported from the old viewer under his email. Jeremy chose the
-- email (2026-12-07). Type the email in the labeler's Reviewer box from now on.
UPDATE reviews      SET reviewer     = 'jeremy.jenrette@noaa.gov' WHERE reviewer     = 'Jeremy Jenrette';
UPDATE annotations  SET annotator    = 'jeremy.jenrette@noaa.gov' WHERE annotator    = 'Jeremy Jenrette';
UPDATE image_status SET completed_by = 'labeler:jeremy.jenrette@noaa.gov' WHERE completed_by = 'labeler:Jeremy Jenrette';

-- Tags and notes on annotations themselves, so a box nobody reviewed through a
-- detection (an original training box such as star24's, or one drawn in the
-- labeler) can carry predation, scallop prey and the other review tags.
-- Reviewed detections keep theirs on `reviews`; these are for the box as drawn.
ALTER TABLE annotations ADD COLUMN IF NOT EXISTS tags  TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE annotations ADD COLUMN IF NOT EXISTS notes TEXT;
CREATE INDEX IF NOT EXISTS idx_annotations_tags ON annotations USING GIN (tags);

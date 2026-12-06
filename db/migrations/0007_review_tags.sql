-- Free-text notes already live on reviews.notes; tags make the common ones
-- (hermit crab, other taxon, interesting) filterable. A tag says what the box
-- is or why it matters; the decision still says what it means for training.
ALTER TABLE reviews ADD COLUMN IF NOT EXISTS tags TEXT[] NOT NULL DEFAULT '{}';
CREATE INDEX IF NOT EXISTS idx_reviews_tags ON reviews USING GIN (tags);

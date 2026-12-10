-- 1) A class rank above the genera: `Asteroidea` = "confirmed a sea star, genus
--    unknown". It has no genus (genus NULL) and no parent; genera stay parentless,
--    so code that walks genus -> species is unchanged. A box relabeled to it is
--    evidence for "a star" only, never for any one genus.
-- 2) The annotator's confidence (0-1) in a box drawn in the labeler. NULL = not
--    recorded (every annotation from before this migration, and non-drawn ones).

DO $$
DECLARE c record;
BEGIN
    FOR c IN SELECT conname FROM pg_constraint
             WHERE conrelid = 'taxa'::regclass AND contype = 'c' LOOP
        EXECUTE format('ALTER TABLE taxa DROP CONSTRAINT %I', c.conname);
    END LOOP;
END $$;

ALTER TABLE taxa ALTER COLUMN genus DROP NOT NULL;
ALTER TABLE taxa
    ADD CONSTRAINT taxa_system_check       CHECK (system IN ('crab', 'star')),
    ADD CONSTRAINT taxa_rank_check         CHECK (rank IN ('class', 'genus', 'species')),
    ADD CONSTRAINT taxa_report_level_check CHECK (report_level IN ('class', 'genus', 'species')),
    ADD CONSTRAINT taxa_genus_rank         CHECK ((rank = 'class') = (genus IS NULL)),
    ADD CONSTRAINT taxa_species_rank       CHECK ((rank = 'species') = (species IS NOT NULL)),
    ADD CONSTRAINT taxa_parent_rank        CHECK ((rank = 'species') = (parent_id IS NOT NULL));

INSERT INTO taxa (system, rank, label, genus, species, common_name, parent_id, report_level)
VALUES ('star', 'class', 'Asteroidea', NULL, NULL, 'sea star, genus unknown', NULL, 'class')
ON CONFLICT (label) DO NOTHING;

INSERT INTO taxon_aliases (alias, taxon_id)
SELECT a, (SELECT taxon_id FROM taxa WHERE label = 'Asteroidea')
FROM unnest(ARRAY['asteroidea', 'starfish', 'sea_star', 'star_sp']) a
ON CONFLICT (alias) DO NOTHING;

ALTER TABLE annotations ADD COLUMN confidence REAL CHECK (confidence BETWEEN 0 AND 1);

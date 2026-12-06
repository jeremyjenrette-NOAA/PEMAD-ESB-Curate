-- predation is a preset tag; reviews whose notes already mention it get the tag
UPDATE reviews SET tags = array_append(tags, 'predation')
WHERE notes ~* 'predat|prey|eating|feeding|consum' AND NOT ('predation' = ANY(tags));

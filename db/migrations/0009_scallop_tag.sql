-- scallop is a preset tag; rejected reviews whose notes say scallop get it
UPDATE reviews SET tags = array_append(tags, 'scallop')
WHERE decision = 'rejected' AND notes ~* 'scallop|placopecten' AND NOT ('scallop' = ANY(tags));

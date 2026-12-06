-- Scallops rejected from the crab/star queues carry a state tag alongside
-- `scallop`: scallop_live, scallop_clapper (dead, valves still hinged) or
-- scallop_dead (single valve or shell). A bare `scallop` tag means the state
-- was not recorded. Nothing to change in the schema; this documents the tags.
SELECT 1;

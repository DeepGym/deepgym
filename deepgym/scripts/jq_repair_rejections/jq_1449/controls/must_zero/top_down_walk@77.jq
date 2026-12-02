def compact: with_entries( if .value.type then .value |= .type else . end);

(def visit(f): f | if type == "object" then map_values(visit(f)) elif type == "array" then map(visit(f)) else . end; visit( if type=="object" and has("properties") then .properties | compact else . end ))

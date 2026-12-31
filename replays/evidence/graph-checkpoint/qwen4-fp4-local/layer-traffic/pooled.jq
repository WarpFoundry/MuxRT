if length!=288 then error("missing pass") else . end |
group_by(.nodes,.n,.kind) |
map(. as $rows |
    {nodes:.[0].nodes,tokens:.[0].n,kind:.[0].kind,requests:length,
     unique_scores:(map(.top)|unique|length),unique_ids:(map(.pred)|unique|length),
     first_variable_layer:([range(40) as $i |
       select(($rows|map(.loads[$i])|unique|length)>1)|$i][0]),
     initial_counts:(map(.loads[:3])|unique)})

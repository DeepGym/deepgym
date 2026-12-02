.Reservations[].Instances[] |
    .Tags[] as $tags |
      "clustername: \(($tags | select(.Key | contains("cluster")) | .Value) // null) - tags: \($tags)"

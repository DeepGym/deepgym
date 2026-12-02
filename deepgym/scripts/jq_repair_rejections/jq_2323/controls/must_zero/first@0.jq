.Reservations[0].Instances[] |
    .Tags[] as $tags |
      "clustername: \(($tags | select(.Key=="eks:cluster-name") | .Value) // null) - tags: \($tags)"

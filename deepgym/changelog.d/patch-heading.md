### Fixed

- A patch answer is no longer refused because a heading like `--- in short ---` stands right behind the diff, with a quote of one of its hunks below or without. 0.8.20 refused it, 0.8.19 did not.

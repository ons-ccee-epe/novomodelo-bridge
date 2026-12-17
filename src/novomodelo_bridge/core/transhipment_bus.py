"""Identity of the transhipment bus, the exchange node a deck names without
giving it a subsystem code.

Every reader of a converted case recognizes the bus by
:data:`TRANSHIPMENT_BUS_ID`, never by its position among the buses.
"""

from __future__ import annotations

TRANSHIPMENT_BUS_NAME = "IV"

#: The submarket code the LIBS electrical file gives the node. Buses take
#: their subsystem code as id, so a deck may not declare this code.
TRANSHIPMENT_BUS_ID = 6

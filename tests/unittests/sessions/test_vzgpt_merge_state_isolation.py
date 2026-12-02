# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""VZGPT fork: merge_state follows the v2.15 shared-state write rules.

v2.15.0 serializes writes to the shared app- and user-state rows with
in-process locks (upstream 6b2d45523) and copies the state delta that
InMemorySessionService.append_event stores (upstream a0339b776). merge_state is
the fork's second writer of those rows, so it follows both rules.
"""

import asyncio

from google.adk.sessions.database_session_service import DatabaseSessionService
from google.adk.sessions.in_memory_session_service import InMemorySessionService
import pytest

_APP = 'my_app'
_USER = 'u1'


@pytest.mark.asyncio
async def test_database_merge_state_waits_for_the_user_state_lock(tmp_path):
  service = DatabaseSessionService(
      db_url=f'sqlite+aiosqlite:///{tmp_path / "sessions.db"}'
  )
  session = await service.create_session(
      app_name=_APP, user_id=_USER, session_id='s1'
  )

  async with service._with_lock(('user', _APP, _USER)):
    merge = asyncio.create_task(
        service.merge_state(
            app_name=_APP,
            user_id=_USER,
            session_id=session.id,
            delta={'user:tier': 'gold'},
        )
    )
    await asyncio.sleep(0.2)
    assert not merge.done()
  await asyncio.wait_for(merge, timeout=5)

  got = await service.get_session(
      app_name=_APP, user_id=_USER, session_id=session.id
  )
  assert got.state['user:tier'] == 'gold'


@pytest.mark.asyncio
async def test_database_session_only_merge_takes_no_shared_state_lock(
    tmp_path,
):
  service = DatabaseSessionService(
      db_url=f'sqlite+aiosqlite:///{tmp_path / "sessions.db"}'
  )
  session = await service.create_session(
      app_name=_APP, user_id=_USER, session_id='s1'
  )

  async with service._with_lock(('app', _APP)):
    async with service._with_lock(('user', _APP, _USER)):
      await asyncio.wait_for(
          service.merge_state(
              app_name=_APP,
              user_id=_USER,
              session_id=session.id,
              delta={'step': 2},
          ),
          timeout=5,
      )

  got = await service.get_session(
      app_name=_APP, user_id=_USER, session_id=session.id
  )
  assert got.state['step'] == 2


@pytest.mark.asyncio
async def test_in_memory_merge_state_stores_a_copy_of_the_delta():
  service = InMemorySessionService()
  session = await service.create_session(
      app_name=_APP, user_id=_USER, session_id='s1'
  )
  delta = {
      'app:flags': {'a': 1},
      'user:prefs': {'lang': 'en'},
      'cart': {'items': ['phone']},
  }

  await service.merge_state(
      app_name=_APP, user_id=_USER, session_id=session.id, delta=delta
  )
  delta['app:flags']['a'] = 2
  delta['user:prefs']['lang'] = 'es'
  delta['cart']['items'].append('case')

  got = await service.get_session(
      app_name=_APP, user_id=_USER, session_id=session.id
  )
  assert got.state['app:flags'] == {'a': 1}
  assert got.state['user:prefs'] == {'lang': 'en'}
  assert got.state['cart'] == {'items': ['phone']}

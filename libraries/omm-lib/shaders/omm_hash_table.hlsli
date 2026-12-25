/*
Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

NVIDIA CORPORATION and its licensors retain all intellectual property
and proprietary rights in and to this software, related documentation
and any modifications thereto. Any use, reproduction, disclosure or
distribution of this software and related documentation without an express
license agreement from NVIDIA CORPORATION is strictly prohibited.
*/

#include "omm_platform.hlsli"
#include "omm.hlsli"
#include "omm_global_cb.hlsli"
#include "omm_common.hlsli"

namespace hashTable
{
	enum class Result
	{
		Null, // not initialized

		Found,
		Inserted,
		ReachedMaxAttemptCount, //
	};

	// returns offset in hash table for a given texCoord key,
	// if Inserted, entry stores primitiveIndex + 1 atomically in slot 0.
	// if Found, entry already holds a primitive with bit-identical texture coordinates.
	// if ReachedMaxAttemptCount, return value is undefined.
	Result FindOrInsertValue(
		OMM_INDEX_BUFFER_TYPE indexBuffer,
		ByteAddressBuffer texCoordBuffer,
		TexCoords texCoords,
		uint hash,
		uint primitiveIndex,
		out uint hashTableEntryIndex)
	{
		hashTableEntryIndex = hash % g_GlobalConstants.TexCoordHashTableEntryCount;

		const uint kMaxNumAttempts	= 16;	// Completely arbitrary.
		const uint kInvalidEntry	= 0;	// Buffer must be cleared before dispatch.
		const uint entryValue		= primitiveIndex + 1;

		ALLOW_UAV_CONDITION
		for (uint attempts = 0; attempts < kMaxNumAttempts; ++attempts)
		{
			uint existingEntry = 0;
			OMM_SUBRESOURCE_CAS(HashTableBuffer, 8 * hashTableEntryIndex, kInvalidEntry, entryValue, existingEntry); // Slot 0 holds primitiveIndex + 1

			// Inserted.
			if (existingEntry == kInvalidEntry)
				return Result::Inserted;

			// Compare texture coordinates bit-for-bit to reject hash collisions.
			const TexCoords existingTexCoords = FetchTexCoords(indexBuffer, texCoordBuffer, existingEntry - 1);
			if (TexCoordsEqual(existingTexCoords, texCoords))
				return Result::Found;

			// Conflict, keep searching using linear probing
			hashTableEntryIndex = (hashTableEntryIndex + 1) % g_GlobalConstants.TexCoordHashTableEntryCount;
		}

		return Result::ReachedMaxAttemptCount;
	}
}

hashTable::Result FindOrInsertOMMEntry(
	OMM_INDEX_BUFFER_TYPE indexBuffer,
	ByteAddressBuffer texCoordBuffer,
	TexCoords texCoords,
	uint subdivisionLevel,
	uint primitiveIndex,
	out uint hashTableEntryIndex)
{
	hashTableEntryIndex = 0;
	if (g_GlobalConstants.EnableTexCoordDeduplication)
	{
		const uint hash = GetHash(texCoords, subdivisionLevel);

		return hashTable::FindOrInsertValue(indexBuffer, texCoordBuffer, texCoords, hash, primitiveIndex, hashTableEntryIndex);
	}
	else
	{
		return hashTable::Result::Null;
	}
}
